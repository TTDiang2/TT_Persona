"""
gguf_backend.py -- llama-server 子进程托管 + OpenAI 兼容接口桥接。

职责边界（审核报告 G.2）：GGUF 是旁路后端，不碰 engine.py 的 bf16 主路径。
  - 方向级人格注入：llama.cpp 原生 --control-vector-scaled，文件由 cvec_convert 产出
  - 流式生成：转发 llama-server /v1/chat/completions，聚合成前端已知的
    meta/delta/done/error SSE 事件（硬约束 #4 格式不变）
  - 生命周期：spawn/健康检查/换参数重启/崩溃重启/随主进程退出

坑位记录：
  - --control-vector-scaled 是 FNAME:SCALE 按':'切分且必须恰好两段，
    Windows 盘符路径（D:/...）会被切坏 —— 所以 spawn 时 cwd 设为 traits 目录，
    全部传相对文件名。
  - llama.cpp 的 control vector 只能在启动时设置（没有热更新端点，已核对
    server.cpp 路由表）。改人格/α/multi 组合 = 重启 llama-server（懒重启：
    参数签名变了就在下次对话前重启，模型加载 5~30s）。
"""

import atexit
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CREATE_NO_WINDOW = 0x0800_0000 if sys.platform == "win32" else 0


def log(*a):
    print("[gguf]", *a, flush=True)


def _appdata_dir():
    base = os.environ.get("APPDATA") or str(Path(__file__).resolve().parent.parent)
    d = Path(base) / "TT_Persona"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rotate(path: Path, keep=200, max_bytes=64 * 1024):
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            path.write_text("\n".join(lines[-keep:]) + "\n", encoding="utf-8")
    except Exception:
        pass


class GgufBackend:
    def __init__(self):
        self.proc = None
        self.sig = None                 # 当前 llama-server 的参数签名
        self.state = "idle"             # idle | starting | ready | error
        self.error = ""
        self.launching = False
        self._lock = threading.Lock()   # 重启互斥
        atexit.register(self.stop)

    # ------------------------------------------------------------ 生命周期

    @staticmethod
    def _pid_path():
        return _appdata_dir() / "llama-server.pid"

    def _kill_stale(self):
        """杀掉上次运行留下的 llama-server（父进程被硬杀时 atexit 不会跑）。

        PID 文件 + 进程名核验，防止 PID 复用误杀无关进程。
        """
        p = self._pid_path()
        try:
            pid = int(p.read_text().strip())
        except Exception:
            return
        is_ours = False
        if sys.platform == "win32":
            try:
                # tasklist 输出是控制台代码页（GBK）——text=True 会在中文 Windows
                # 上抛 UnicodeDecodeError，孤儿清理直接失效（复审 L0）
                out = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                    capture_output=True, timeout=10).stdout.decode(
                        "gbk", errors="ignore")
                is_ours = "llama-server" in out.lower()
            except Exception:
                is_ours = False
        else:
            try:
                with open(f"/proc/{pid}/comm", encoding="utf-8") as f:
                    is_ours = "llama-server" in f.read()
            except Exception:
                is_ours = False
        if is_ours:
            log("清理残留 llama-server pid=", pid)
            try:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                                   capture_output=True, timeout=10)
                else:
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            p.unlink()
        except Exception:
            pass

    def _port_busy(self, port):
        import socket
        s = socket.socket()
        s.settimeout(0.4)
        try:
            return s.connect_ex(("127.0.0.1", port)) == 0
        finally:
            s.close()

    @staticmethod
    def find_bin(cfg_bin):
        p = Path(cfg_bin)
        if p.is_absolute() and p.exists():
            return str(p)
        found = shutil.which(cfg_bin)
        if found:
            return found
        # 常见安装位置的兜底探测（作者机结构，但不写死为唯一路径）
        for guess in ("D:/AI/LLM/llama-b9284-bin-win-cuda-13.1-x64/llama-server.exe",):
            if Path(guess).exists():
                return guess
        return None

    def _spawn(self, settings, cvec_args, traits_dir: Path, layer_range=None):
        """拉起 llama-server。

        cvec_args 是相对 traits_dir 的 ('file', strength) 列表；
        layer_range 是 0-based 的 [start, end]（含端点），经
        --control-vector-layer-range 传给 llama.cpp（多层注入用）。
        """
        model = settings.get("gguf_path")
        bin_path = self.find_bin(settings.get("llama_server_bin", "llama-server"))
        if not bin_path:
            raise RuntimeError(
                f"找不到 llama-server（配置：{settings.get('llama_server_bin')}）。"
                "请到「设置」填 llama_server_bin 的完整路径。")
        if not Path(model).exists():
            raise RuntimeError(f"GGUF 模型文件不存在：{model}。请到「设置」修正 gguf_path。")

        port = int(settings.get("gguf_port", 8792))
        args = [
            bin_path,
            "-m", str(model),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", str(int(settings.get("gguf_ngl", 999))),
            "-c", str(int(settings.get("gguf_ctx", 8192))),
        ]
        for fname, strength in cvec_args:
            args += ["--control-vector-scaled", f"{fname}:{strength:.3f}"]
        if layer_range:
            args += ["--control-vector-layer-range", str(int(layer_range[0])),
                     str(int(layer_range[1]))]

        log_path = _appdata_dir() / "llama-server.log"
        _rotate(log_path)
        logf = open(log_path, "a", encoding="utf-8", errors="ignore")
        logf.write(f"\n===== {time.strftime('%H:%M:%S')} spawn =====\n")

        creationflags = CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            args, cwd=str(traits_dir),
            stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=creationflags)
        logf.close()
        try:
            self._pid_path().write_text(str(self.proc.pid), encoding="utf-8")
        except Exception:
            pass
        self.sig = (str(model), tuple(cvec_args), port, str(bin_path),
                    int(settings.get("gguf_ngl", 999)), int(settings.get("gguf_ctx", 8192)),
                    tuple(layer_range) if layer_range else None)
        log("spawn pid=", self.proc.pid, " port=", port,
            " cvec=", cvec_args or "无", " range=", layer_range or "全")

    def stop(self):
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        except Exception:
            pass
        self.proc = None
        self.sig = None
        self.state = "idle"
        try:
            self._pid_path().unlink()
        except Exception:
            pass
        log("llama-server 已停止")

    def _alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _health(self, timeout_s):
        """轮询 /health 直到 200（llama.cpp 加载完模型才回 200）"""
        port = int(self.sig[2])
        url = f"http://127.0.0.1:{port}/health"
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if not self._alive():
                raise RuntimeError(self._crash_reason())
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    if r.status == 200:
                        return True
            except urllib.error.HTTPError as e:
                if e.code == 503:
                    pass  # 还在加载
                else:
                    pass
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server {timeout_s}s 内未就绪（日志：llama-server.log）")

    def _crash_reason(self):
        log_path = _appdata_dir() / "llama-server.log"
        tail = ""
        if log_path.exists():
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:])
        return f"llama-server 进程退出。日志最后几行：\n{tail or '（空）'}"

    def ensure(self, settings, cvec_args, traits_dir: Path, timeout_s=300, layer_range=None):
        """确保 llama-server 以这套参数在跑；签名不同则懒重启。

        layer_range：0-based [start, end]（含端点），多层注入的生效范围。
        """
        port = int(settings.get("gguf_port", 8792))
        new_sig = (str(settings.get("gguf_path")), tuple(cvec_args), port,
                   str(self.find_bin(settings.get("llama_server_bin", "llama-server"))),
                   int(settings.get("gguf_ngl", 999)), int(settings.get("gguf_ctx", 8192)),
                   tuple(layer_range) if layer_range else None)
        with self._lock:
            if self._alive() and self.sig == new_sig:
                self.state = "ready"
                return
            if self.launching:
                # 另一个线程正在拉起：等它收尾
                t0 = time.time()
                while self.launching and time.time() - t0 < timeout_s:
                    time.sleep(0.3)
                if self._alive() and self.sig == new_sig:
                    return
            self.launching = True
            self.state = "starting"
            self.error = ""
            try:
                self.stop()
                self._kill_stale()   # 硬杀父进程留下的孤儿（占着端口会让新进程白跑）
                if self._port_busy(port):
                    raise RuntimeError(
                        f"端口 {port} 被占用，且不是本工具管理的 llama-server。"
                        f"请结束那个进程，或在设置里换一个 gguf_port。")
                self._spawn(settings, cvec_args, traits_dir, layer_range=layer_range)
                self._health(timeout_s)
                self.state = "ready"
                log("就绪")
            except Exception as e:
                self.state = "error"
                self.error = str(e)
                self.stop()
                log("启动失败：", e)
                raise
            finally:
                self.launching = False

    def restart(self, settings, traits_dir: Path):
        """/api/engine/reload 用：清注入重启（baseline）"""
        self.ensure(settings, [], traits_dir)

    def will_restart(self, settings, cvec_args, traits_dir: Path, layer_range=None) -> bool:
        """按 ensure 的签名规则预判：下次对话会不会触发重启（给 UI 提前提示用）"""
        port = int(settings.get("gguf_port", 8792))
        new_sig = (str(settings.get("gguf_path")), tuple(cvec_args), port,
                   str(self.find_bin(settings.get("llama_server_bin", "llama-server"))),
                   int(settings.get("gguf_ngl", 999)), int(settings.get("gguf_ctx", 8192)),
                   tuple(layer_range) if layer_range else None)
        return not (self._alive() and self.sig == new_sig)

    # ------------------------------------------------------------ 生成

    def chat_stream(self, messages, temperature=0.7, max_tokens=220, top_p=0.9,
                    thinking=False, cancel=None, timeout=600):
        """生成器：yield (type, payload)，与 engine.stream 的事件格式一致。

        thinking=False 时关掉模型自带的思考输出（chat_template_kwargs）；
        兜底处理：万一模板不认这个参数，reasoning_content 的增量会被跳过，
        只透传正文 content。
        cancel 置位时直接断开 HTTP 连接 —— llama-server 检测到客户端
        断开会中止生成。
        """
        if self.state != "ready" or not self._alive():
            yield "error", self.error or "GGUF 后端未就绪"
            return
        port = int(self.sig[2])
        body = json.dumps({
            "messages": [{"role": m.get("role"), "content": m.get("content")}
                         for m in messages],
            "temperature": max(temperature, 1e-5),
            "top_p": top_p,
            "max_tokens": int(max_tokens),
            "repeat_penalty": 1.05,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.time()
        n_tok = 0
        first = None
        attempts = 0
        while True:
            attempts += 1
            err_msg = None
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
                for raw in resp:
                    if cancel is not None and cancel.is_set():
                        break
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    if obj.get("error"):
                        err_msg = obj["error"].get("message", str(obj["error"]))
                        break
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    chunk = delta.get("content")
                    if chunk is None and thinking:
                        chunk = delta.get("reasoning_content")
                    if chunk:
                        if first is None:
                            first = time.time() - t0
                        n_tok += 1
                        yield "delta", chunk
                resp.close()
            except Exception as e:
                err_msg = f"GGUF 请求失败：{type(e).__name__}: {e}"
            # spawn 刚完成时首个请求可能撞上初始化窗口（Failed to parse input），
            # 一个 token 都没出的 parse 类错误重试一次
            if err_msg and n_tok == 0 and attempts == 1 and "parse" in err_msg.lower():
                log("首个请求报 parse 错误，重试一次：", err_msg[:120])
                time.sleep(0.5)
                continue
            if err_msg:
                yield "error", err_msg
                return
            break
        dt = max(time.time() - t0, 1e-3)
        if cancel is None or not cancel.is_set():
            yield "done", {"seconds": round(dt, 2),
                           "tok_per_s": round(n_tok / dt, 1),
                           "first_token": round(first, 2) if first else None}

    # ------------------------------------------------------------ 状态

    def snapshot(self):
        st = {
            "backend": "gguf",
            "gguf_ready": self.state == "ready",
            "state": self.state,
            "error": self.error,
            "busy": self._alive() and (self.launching or self.state == "starting"),
        }
        return st


gguf = GgufBackend()
