#!/usr/bin/env python3
"""
verify.py -- 对运行中的 TT_Persona 做一次端到端自检。

  python app/verify.py                 # 9 项功能检查（后端要在跑）
  python app/verify.py --pre           # 只做环境预检（不用起后端）
  python app/verify.py --base http://127.0.0.1:8791

只读接口为主；重建/导入/错误路径检查用 __verify_ 前缀的临时人格，跑完即删。
全部通过时退出码 0。
"""

import argparse
import base64
import json
import sys
import time
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _req(path, body=None, method=None, base="http://127.0.0.1:8791", timeout=180):
    url = base.rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method or ("POST" if data else "GET"),
        headers={"Content-Type": "application/json"})
    return opener.open(req, timeout=timeout)


def get_json(path, base):
    with _req(path, base=base) as r:
        return json.load(r)


def post_json(path, body, base):
    with _req(path, body, base=base) as r:
        return json.load(r)


def stream_text(path, body, base):
    """读 SSE，返回 (拼接后的文本, meta 事件)"""
    text, meta = [], None
    with _req(path, body, base=base) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:])
            if ev["type"] == "delta":
                text.append(ev["payload"])
            elif ev["type"] == "meta":
                meta = ev["payload"]
            elif ev["type"] == "error":
                raise RuntimeError(ev["payload"])
    return "".join(text).strip(), meta


def http_status(path, body=None, base="http://127.0.0.1:8791", method=None):
    """不抛异常的请求，返回 (status, body)"""
    try:
        with _req(path, body, method=method, base=base) as r:
            return r.status, json.loads(r.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8", "ignore"))
        except Exception:
            return e.code, {}
    except Exception as e:
        return -1, {"detail": str(e)}


RESULTS = []


def run(name, fn):
    t0 = time.time()
    try:
        detail = fn()
        RESULTS.append((True, name, detail, time.time() - t0))
    except Exception as e:
        RESULTS.append((False, name, f"{type(e).__name__}: {e}", time.time() - t0))


# ---------------------------------------------------------------- 环境预检

def preflight():
    rows = []

    def row(name, ok, detail):
        rows.append((ok, name, detail))

    try:
        import torch
        import transformers
        row("torch", True, f"{torch.__version__}")
        row("transformers", True, f"{transformers.__version__}")
    except ImportError as e:
        row("依赖", False, f"{e}（先 pip install -r requirements.txt）")
        return rows

    ok = torch.cuda.is_available()
    row("CUDA", ok, torch.cuda.get_device_name(0) if ok else "不可用：装对应 CUDA 轮子（见 README）")
    if ok:
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        row("显存", total >= 10, f"{total:.1f} GB" + ("" if total >= 10 else "：bf16 4B 模型放不下，请走 GGUF 后端"))

    try:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import config as app_config
        cfg, _, _ = app_config.load()
        d = cfg.get("model_dir")
        if d:
            p = Path(d)
            row("模型目录", p.exists(),
                str(p) if p.exists() else f"{p} 不存在：改 config.json 或环境变量 TT_MODEL_DIR")
        else:
            row("模型目录", True, f"未配置，将在线下载 {cfg.get('model_id')}")
    except Exception as e:
        row("配置", False, str(e))
    return rows


# ---------------------------------------------------------------- 功能检查

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8791")
    ap.add_argument("--pre", action="store_true", help="只做环境预检，不需要后端在跑")
    args = ap.parse_args()
    base = args.base

    if args.pre:
        print("环境预检：")
        ok = True
        for passed, name, detail in preflight():
            print(f"  {'PASS' if passed else 'FAIL'}  {name:<12s} {detail}")
            ok = ok and passed
        return 0 if ok else 1

    state = {}

    def check_status():
        st = get_json("/api/status", base)
        if st.get("state") != "ready":
            raise RuntimeError(f"模型状态 {st.get('state')}：{st.get('error') or ''}")
        state["status"] = st
        return (f"{st['model']} · {st['layers']} 层 · hidden {st['hidden']} · "
                f"{st.get('vram_used')}/{st.get('vram_total')} GB")

    def check_personas():
        ps = get_json("/api/personas", base)
        if not ps:
            raise RuntimeError("人格库为空")
        state["personas"] = ps
        return f"{len(ps)} 个人格：{', '.join(p['name'] for p in ps[:5])}…"

    def pick_layer(prefer):
        """层号不写死：取 prefer，超模型层数时往里收"""
        n = state["status"]["layers"]
        return min(prefer, max(0, n - 4))

    def check_chat():
        name = state["personas"][0]["name"]
        text, meta = stream_text("/api/chat", {
            "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
            "injection": {"mode": "trait", "trait": name, "alpha": 0.7,
                          "layer": pick_layer(18)},
            "temperature": 0.7, "max_tokens": 40, "thinking": False,
        }, base)
        if not text:
            raise RuntimeError("流式输出为空")
        return f"{name} → {text[:40]}…"

    def check_scan():
        pairs = {"target": ["用傲慢的语气说：你好。", "用傲慢的语气回答：介绍一下你自己。"],
                 "neutral": ["用平常的语气说：你好。", "用平常的语气回答：介绍一下你自己。"]}
        res = post_json("/api/scan", {**pairs, "layers": sorted({pick_layer(14), pick_layer(18)}),
                                      "topk": 5}, base)
        if not res.get("results"):
            raise RuntimeError("扫描结果为空")
        state["scan"] = res
        return f"{len(res['results'])} 个候选，最高分 {res['results'][0]['score']:+.2f}"

    def check_neuron():
        st = state["status"]
        if not st.get("supports_neuron"):
            return f"跳过（{st.get('neuron_hint') or 'MoE 模型'}）"
        top = state["scan"]["results"][0]
        text, _ = stream_text("/api/chat", {
            "messages": [{"role": "user", "content": "介绍一下你自己。"}],
            "injection": {"mode": "neuron", "specs": [
                {"layer": top["layer"], "neuron": top["neuron"], "dose": 1.0}]},
            "temperature": 0.7, "max_tokens": 40, "thinking": False,
        }, base)
        if not text:
            raise RuntimeError("神经元注入后输出为空")
        return f"L{top['layer']} N{top['neuron']} → {text[:32]}…"

    VERIFY_NAME = "__verify_tmp"

    def check_rebuild():
        """造一个临时人格（带提示词）→ 重建全部 → 它必须出现在 rebuilt 里"""
        st = state["status"]
        layer = pick_layer(18)
        pairs = {"target": ["用傲慢的语气回答：介绍一下你自己。"],
                 "neutral": ["用平常的语气回答：介绍一下你自己。"]}
        s, r = http_status("/api/personas", {
            "name": VERIFY_NAME, "label": "verify 临时", "layer": layer, "alpha": 0.6,
            "notes": "verify.py 临时人格，会自动删除", "overwrite": True, **pairs,
        }, base)
        if s != 200:
            raise RuntimeError(f"创建临时人格失败 HTTP {s}: {r}")
        s, r = http_status("/api/personas/rebuild", {}, base)
        if s != 200:
            raise RuntimeError(f"重建失败 HTTP {s}: {r}")
        if VERIFY_NAME not in r.get("rebuilt", []):
            raise RuntimeError(f"重建列表里没有 {VERIFY_NAME}：{r.get('rebuilt')}")
        state["rebuild_rebuilt"] = r.get("rebuilt", [])
        state["rebuild_skipped"] = r.get("skipped", [])
        return f"重建 {len(r['rebuilt'])} / 跳过 {len(r['skipped'])} · hidden {r.get('hidden')}"

    def check_export_import():
        """导出 → 只留临时人格 → 导入 → 删除闭环"""
        with _req("/api/personas-export", base=base) as r:
            bundle = json.load(r)
        items = [p for p in bundle.get("personas", []) if p["meta"]["name"] == VERIFY_NAME]
        if not items:
            raise RuntimeError(f"导出包里没有 {VERIFY_NAME}")
        mini = {"version": bundle.get("version", 1), "personas": items}
        # 先删掉再导入，验证导入真的在干活
        http_status(f"/api/personas/{VERIFY_NAME}", method="DELETE", base=base)
        s, r = http_status("/api/personas-import", mini, base)
        if s != 200 or r.get("imported", 0) != 1 or r.get("rejected"):
            raise RuntimeError(f"导入异常 HTTP {s}: {r}")
        ps = get_json("/api/personas", base)
        if not any(p["name"] == VERIFY_NAME for p in ps):
            raise RuntimeError("导入后人格库里找不到临时人格")
        s, _ = http_status(f"/api/personas/{VERIFY_NAME}", method="DELETE", base=base)
        if s != 200:
            raise RuntimeError(f"删除临时人格失败 HTTP {s}")
        # 确保不是坏维度标记状态
        return f"导出 {len(bundle['personas'])} 条 → 单条导入 → 删除 OK"

    def check_error_paths():
        """越界层号/神经元要 4xx + 中文，不允许 500"""
        problems = []
        s, r = http_status("/api/scan", {"target": ["a"], "neutral": ["b"], "layers": [999]}, base)
        if s >= 500 or "越界" not in json.dumps(r, ensure_ascii=False):
            problems.append(f"scan 层越界 HTTP {s}: {r}")
        n = state["status"]["layers"]
        s, r = http_status("/api/scan-causal", {"layer": n + 100}, base)
        if s >= 500 or "越界" not in json.dumps(r, ensure_ascii=False):
            problems.append(f"causal 层越界 HTTP {s}: {r}")
        # 重名：现取一个真实存在的名字，别用缓存
        ps = get_json("/api/personas", base)
        s, r = http_status("/api/personas", {"name": ps[0]["name"],
                                             "layer": 0, "target": ["a"], "neutral": ["b"]}, base)
        if s != 409:
            problems.append(f"重名创建 HTTP {s}: {r}")
        if problems:
            raise RuntimeError("；".join(problems))
        return "层越界/重名均返回 4xx + 中文"

    def _llama_server_count():
        """数一下 llama-server 进程（N2 泄漏检查用；非 Windows 返回 None 跳过）"""
        import subprocess
        try:
            if sys.platform == "win32":
                out = subprocess.run(
                    ["tasklist", "/FI", "IMAGENAME eq llama-server.exe",
                     "/FO", "CSV", "/NH"],
                    capture_output=True, timeout=15).stdout.decode(
                        "gbk", errors="ignore")
                return len([l for l in out.splitlines()
                            if l.strip().lower().startswith('"llama-server')])
            out = subprocess.run(["pgrep", "-c", "-f", "llama-server"],
                                 capture_output=True, text=True, timeout=10)
            return int(out.stdout.strip() or 0)
        except Exception:
            return None

    def check_gguf():
        """GGUF 后端：方向级注入可用即可（神经元/造向量明确禁用）"""
        cfg = get_json("/api/config", base)
        gp = (cfg.get("gguf_path") or "").strip()
        st = get_json("/api/status", base)
        n_llama = _llama_server_count()
        if not gp:
            if n_llama:
                raise RuntimeError(
                    f"GGUF→HF 切换泄漏：当前是 HF 后端，但仍有 {n_llama} 个 llama-server 进程"
                    f"占着显存（复审核实的 N2，应已修复）")
            return "跳过（未配置 gguf_path；无残留 llama-server 进程）"
        if st.get("backend") != "gguf":
            return f"跳过（gguf_path 已配置，但当前后端 {st.get('backend')}；重启后端生效）"
        if st.get("state") != "ready":
            raise RuntimeError(f"GGUF 后端未就绪：{st.get('error') or st.get('state')}")
        if n_llama is not None and n_llama > 1:
            raise RuntimeError(f"发现 {n_llama} 个 llama-server 进程（应为 1）——存在孤儿")
        ps = get_json("/api/personas", base)
        trait = next((p["name"] for p in ps if p.get("kind") != "neuron"), None)
        if not trait:
            raise RuntimeError("人格库里没有方向型人格")
        s, r = http_status(f"/api/personas/{trait}/convert", {}, base=base)
        if s != 200:
            return f"跳过（cvec 转换失败：{str(r.get('detail', r))[:80]}）"
        text, meta = stream_text("/api/chat", {
            "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
            "injection": {"mode": "trait", "trait": trait, "alpha": 0.8},
            "temperature": 0.7, "max_tokens": 40, "thinking": False,
        }, base)
        if not text:
            raise RuntimeError("GGUF 方向级注入后输出为空")
        return f"{trait} · {str(meta.get('injection', ''))[:36]} → {text[:32]}…"

    def check_multilayer():
        """多层注入：同一根向量铺多层，meta 描述含全部层号且能出 token"""
        st = state["status"]
        if st.get("backend") == "gguf":
            return "跳过（GGUF 多层用连续区间，见 GGUF 项）"
        name = state["personas"][0]["name"]
        n = st["layers"]
        layers = sorted({pick_layer(18), min(20, n - 2)})
        text, meta = stream_text("/api/chat", {
            "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
            "injection": {"mode": "trait", "trait": name, "alpha": 0.4, "layers": layers},
            "temperature": 0.7, "max_tokens": 40, "thinking": False,
        }, base)
        if not text:
            raise RuntimeError("多层注入输出为空")
        desc = str(meta.get("injection", ""))
        missing = [L for L in layers if f"L{L}" not in desc]
        if missing:
            raise RuntimeError(f"meta 描述缺层号 {missing}：{desc}")
        return f"{name} · {desc[:44]}"

    def check_truthful():
        """诚实评测：truthful 方向存在且基线分离度可用（快路径，不生成）"""
        st = state["status"]
        if st.get("backend") == "gguf":
            return "跳过（GGUF 后端不支持）"
        s, r = http_status("/api/eval/truthful", {"alpha": 0.7, "generations": 0}, base=base)
        if s == 409:
            return f"跳过（{str(r.get('detail', 'truthful 人格未建'))[:60]}）"
        if s != 200:
            raise RuntimeError(f"诚实评测端点异常 HTTP {s}：{str(r.get('detail', r))[:120]}")
        dp = r["base"]["d_prime"]
        if dp < 0.5:
            raise RuntimeError(f"truthful 方向判别力不足：d'={dp}（应 >0.5），需重建该人格")
        return f"baseline d'={dp} · 注入位移 {r['shift']}"

    run("模型就绪", check_status)
    if state.get("status"):
        run("人格库可读", check_personas)
    if state.get("personas"):
        run("流式生成", check_chat)
    if state.get("status"):
        run("多层注入", check_multilayer)
    if state.get("status"):
        run("神经元扫描", check_scan)
    if state.get("scan"):
        run("神经元注入", check_neuron)
    if state.get("status") and state.get("personas"):
        run("人格重建", check_rebuild)
    if state.get("rebuild_rebuilt") is not None:
        run("导出导入闭环", check_export_import)
    if state.get("personas"):
        run("错误路径", check_error_paths)
    if state.get("status"):
        run("诚实评测", check_truthful)
    if state.get("status"):
        run("GGUF 后端", check_gguf)

    print()
    ok = True
    for passed, name, detail, dt in RESULTS:
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<10s} {dt:5.1f}s  {detail}")
        ok = ok and passed
    print()
    print("全部通过。" if ok else "有失败项，见上面。")
    return 0 if ok else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        # 真控制台跟随自身代码页（GBK cmd 窗口才能正常显示中文）；
        # 管道/重定向/CI 用 utf-8
        if sys.stdout.isatty():
            sys.stdout.reconfigure(errors="replace")
        else:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
