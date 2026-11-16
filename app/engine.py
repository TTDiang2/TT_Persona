"""
engine.py -- 常驻模型 + 两种注入 + 流式生成 + 神经元扫描。

只做一件事：把 neuron_steer.py 里验证过的机制包装成服务端可调用的对象。
"""

import base64
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from queue import Empty

import torch
import transformers
from transformers import AutoProcessor, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

import config as app_config

ROOT = Path(__file__).resolve().parent.parent
TRAIT_DIR = app_config.traits_dir()
DATA_DIR = Path(__file__).resolve().parent / "data"
CALIB_TEXT = (
    "The residual stream is the shared highway of a transformer. "
    "每一层都从这条通道里读取信息，再把计算结果加回去。"
)


def log(*a):
    print("[engine]", *a, flush=True)


def _has_ffn(layer):
    """这一层是否带前馈模块（dense 的 mlp，或者 MoE 的 moe / feed_forward）"""
    return any(hasattr(layer, a) for a in ("mlp", "moe", "feed_forward"))


def dense_mlp(layer):
    """取出可做神经元干预的 dense MLP；MoE 层返回 None"""
    for attr in ("mlp", "feed_forward"):
        ff = getattr(layer, attr, None)
        if ff is not None and hasattr(ff, "down_proj"):
            return ff
    return None


class _CancelCriteria(StoppingCriteria):
    """cancel 事件置位后，下一次 token 边界上叫停 model.generate"""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores=None, **kwargs):
        done = self.event is not None and self.event.is_set()
        # 生成循环里会和 1D 的 unfinished_sequences 按位与，必须返回 (batch,) 而不是 (batch,1)
        return torch.full((input_ids.shape[0],), bool(done), dtype=torch.bool,
                          device=input_ids.device)


class Engine:
    def __init__(self):
        self.tok = None
        self.model = None
        self.layers = None
        self.cfg = None
        self.device = None
        self.settings, self.env_active, self.sources = app_config.load()
        self.state = "idle"          # idle | loading | ready | error
        self.model_name = str(self.settings.get("model_id", "")).split("/")[-1]
        self.error = ""
        self.lock = threading.Lock()  # 单卡串行
        self.task = ""                # 当前占锁的任务名（给 UI 显示）
        self.progress = None          # {task, current, total}：长扫描任务的进度
        self.cancel = threading.Event()  # 试层/因果扫描/重建的取消开关（开始时 clear）
        self.norms = {}
        self.norms_all = None        # 全层残差范数缓存（一次前向批量算）
        self.tokens_generated = 0
        self.gen_seconds = 0.0
        self.gen_hist = []            # 最近 10 次生成速度（滑动平均用）
        TRAIT_DIR.mkdir(exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 加载

    def load_async(self):
        if self.state in ("loading", "ready"):
            return
        threading.Thread(target=self._load, daemon=True).start()

    def reload_async(self):
        """重读配置、卸载旧模型、重新加载。error 态自救和换模型路径都走这里。"""
        if self.state == "loading":
            return False
        threading.Thread(target=self._reload, daemon=True).start()
        return True

    def _reload(self):
        with self._busy("加载模型"):
            self.state = "loading"
            self.error = ""
            self.settings, self.env_active, self.sources = app_config.load()
            # 卸载旧模型，把显存吐出来再装新的
            self.model = None
            self.tok = None
            self.layers = None
            self.cfg = None
            self.norms.clear()
            self.norms_all = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._load()

    def _resolve_model(self):
        """把配置解析成实际加载来源。用户显式配置的路径不存在时硬报错，
        绝不静默回落到 HF 下载（P1-2）；只有内置默认路径失效才允许在线加载。"""
        s = self.settings
        d = (s.get("model_dir") or "").strip()
        if d:
            p = Path(d)
            if p.exists():
                return str(p), None
            if self.sources.get("model_dir") in ("file", "env"):
                where = "环境变量 TT_MODEL_DIR" if self.sources.get("model_dir") == "env" \
                    else f"配置文件 {app_config.config_path()}"
                return None, (f"模型目录不存在：{p}\n"
                              f"（来自 {where}）请到「设置」修正模型路径；"
                              f"或清空 model_dir 改为从 HF 在线加载 {s.get('model_id')}。")
            # 只是内置默认路径在换机上不存在：按 repo id 在线加载
            log("本地模型目录不存在，正在从 HF 下载：", s.get("model_id"))
            return s.get("model_id"), None
        log("未配置 model_dir，正在从 HF 下载：", s.get("model_id"))
        return s.get("model_id"), None

    def _vram_preflight(self, model_id):
        """加载前的显存预检：权重 + 1.5GB 余量。返回空串表示通过。"""
        if not torch.cuda.is_available():
            return "未检测到 NVIDIA GPU：本工具需要 CUDA 才能加载模型。"
        p = Path(model_id)
        if not p.is_dir():
            return ""  # HF 在线加载无法预估体积，跳过
        need = sum(f.stat().st_size for f in p.glob("*.safetensors")) / 2 ** 30
        if not need:
            return ""
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        if free < need + 1.5:
            return (f"显存余量不足：模型权重约 {need:.1f}GB，当前空闲仅 {free:.1f}GB。"
                    f"请关闭占用显存的程序后重试；8GB 显卡请改用 GGUF 后端"
                    f"（设置 → gguf_path）。")
        return ""

    @staticmethod
    def _explain_load_error(e):
        s = str(e)
        name = type(e).__name__
        # 已经是人话（含中文）的错误不再加前缀
        if any("\u4e00" <= c <= "\u9fff" for c in s):
            return s
        if "OutOfMemory" in name or "out of memory" in s.lower():
            return ("显存不足：加载约需 10GB 空闲显存。"
                    "请关闭其他占用显存的程序后点「重试加载」；"
                    "8GB 显卡请改用 GGUF 后端（设置 → gguf_path）。")
        if "Repo id" in s:
            return ("模型仓库 ID 不合法（形如 org/name）。"
                    "请到「设置」修正 model_id。")
        if "视频驱动" in s or ("CUDA" in s and "driver" in s.lower()):
            return f"CUDA 初始化失败（驱动或架构不匹配？）：{s[:200]}"
        if not torch.cuda.is_available():
            return "未检测到 NVIDIA GPU：本工具需要 CUDA 才能加载模型。"
        return f"{name}: {s}"

    def _load(self):
        self.state = "loading"
        t0 = time.time()
        try:
            model_id, err = self._resolve_model()
            if err:
                raise RuntimeError(err)
            self.model_name = (Path(model_id).name if Path(model_id).exists()
                               else model_id.split("/")[-1])
            pre = self._vram_preflight(model_id)
            if pre:
                raise RuntimeError(pre)
            dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
                self.settings.get("dtype"), torch.bfloat16)
            trust = bool(self.settings.get("trust_remote_code", True))
            self.tok_proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust)
            self.tok = self.tok_proc.tokenizer
            self.model = None
            last_err = None
            for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
                cls = getattr(transformers, name, None)
                if cls is None:
                    continue
                try:
                    self.model = cls.from_pretrained(
                        model_id, dtype=dtype,
                        device_map=self.settings.get("device", "cuda"),
                        low_cpu_mem_usage=True)
                    break
                except Exception as e:
                    last_err = e
                    log(name, "失败", e)
            if self.model is None:
                # 透传最后一次的真实异常（OOM 等靠它翻译成人话）
                raise last_err if last_err is not None else RuntimeError("无法加载模型")
            self.model.eval()
            impl = getattr(self.model.config, "_attn_implementation", "")
            self.layers = self._find_layers()
            self.cfg = getattr(self.model.config, "text_config", self.model.config)
            self.device = next(self.model.parameters()).device
            self.state = "ready"
            log(f"模型就绪 {time.time() - t0:.1f}s  层数={len(self.layers)}"
                f"  attn={impl or '?'}  dtype={self.settings.get('dtype')}")
        except Exception as e:
            self.state = "error"
            self.error = self._explain_load_error(e)
            log("加载失败", self.error)

    def _find_layers(self):
        for path in ("model.layers", "model.language_model.layers",
                     "language_model.model.layers", "language_model.layers"):
            obj, ok = self.model, True
            for part in path.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    ok = False
                    break
            if ok and hasattr(obj, "__len__") and len(obj) and _has_ffn(obj[0]):
                return obj
        raise RuntimeError("找不到层列表")

    def require(self):
        if self.state != "ready":
            raise RuntimeError(f"模型未就绪（{self.state}）")

    @contextmanager
    def _busy(self, task_name):
        """持锁干活并登记任务名，UI 的「占线中」用它显示是谁在占"""
        with self.lock:
            self.task = task_name
            try:
                yield
            finally:
                self.task = ""

    def _check_layer(self, L):
        n = len(self.layers) if self.layers else 0
        if not (0 <= int(L) < n):
            raise RuntimeError(
                f"层号越界：{L} 不在 0~{n - 1} 范围内。"
                f"换模型后层号语义会变，请重新试层或重扫。")

    def _check_neuron(self, layer, neuron):
        mlp = dense_mlp(self.layers[layer])
        if mlp is None:
            raise RuntimeError(self.supports_neuron()[1])
        n = mlp.down_proj.weight.shape[1]
        if not (0 <= int(neuron) < n):
            raise RuntimeError(
                f"神经元编号越界：{neuron} 不在 0~{n - 1} 范围内（L{layer} 共 {n} 个）。")

    def supports_neuron(self):
        """神经元模式需要每层都有一个 dense down_proj；MoE 模型给不了"""
        if not self.layers:
            return False, "模型尚未就绪"
        if dense_mlp(self.layers[0]) is None:
            n = getattr(self.cfg, "num_experts", None)
            tag = f"（{n} 个专家）" if n else ""
            return False, f"这个模型是 MoE 结构{tag}，专家层里没有统一的 down_proj。神经元模式请改用「人格方向」"
        return True, ""

    # ------------------------------------------------------------ 状态

    def status(self):
        st = {
            "state": self.state,
            "error": self.error,
            "busy": self.lock.locked(),
            "task": self.task if self.lock.locked() else "",
            "progress": dict(self.progress) if self.progress else None,
            "layers": len(self.layers) if self.layers else 0,
            "hidden": getattr(self.cfg, "hidden_size", 0),
            "intermediate": getattr(self.cfg, "intermediate_size", 0),
            "model": self.model_name,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        ok, why = self.supports_neuron()
        st["supports_neuron"] = ok
        st["neuron_hint"] = why
        if torch.cuda.is_available():
            st["vram_used"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
            st["vram_total"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
        if self.gen_hist:
            st["tok_per_s"] = round(sum(self.gen_hist) / len(self.gen_hist), 1)
        st["port"] = int(self.settings.get("port", 8791))
        st["dtype"] = self.settings.get("dtype")
        st["gguf_path"] = self.settings.get("gguf_path") or ""
        return st

    # ------------------------------------------------------------ 剂量

    @torch.no_grad()
    def residual_norm(self, layer):
        if layer in self.norms:
            return self.norms[layer]
        norms = self.residual_norms_all()
        return norms[layer]

    @torch.no_grad()
    def residual_norms_all(self):
        """一次前向抓全部层的残差中位范数（多层注入 / GGUF 多层转换用）。

        norms_all[L] = ‖r_L‖，与 hs[L+1]（block L 输出）同源。
        """
        if self.norms_all is None:
            enc = self.tok(CALIB_TEXT, return_tensors="pt",
                           truncation=True, max_length=256).to(self.device)
            hs = self.model(**enc, output_hidden_states=True).hidden_states
            self.norms_all = [float(h.float().norm(dim=-1).median()) for h in hs[1:]]
            # 单层缓存也一起填上
            for i, v in enumerate(self.norms_all):
                self.norms.setdefault(i, v)
        return self.norms_all

    @staticmethod
    def describe_layers(layers):
        """[16,17,...,24] → "L16-24(9层)"；离散 → "L16,L18,L24" """
        if not layers:
            return "无"
        layers = sorted(layers)
        parts, start, prev = [], layers[0], layers[0]
        for L in layers[1:] + [None]:
            if L is not None and L == prev + 1:
                prev = L
                continue
            if prev == start:
                parts.append(f"L{start}")
            elif prev == start + 1:
                parts.append(f"L{start}")
                parts.append(f"L{prev}")
            else:
                parts.append(f"L{start}-{prev}({prev - start + 1}层)")
            if L is not None:
                start = prev = L
        return ",".join(parts)

    # ------------------------------------------------------------ 注入

    def install(self, injection):
        """返回 (handles, 描述字符串)。

        任何分支中途失败都要先摘掉已注册的 hook 再抛——否则泄漏的注入
        会一直作用到 reload。注意 handles 由外层创建并传入 _install 追加，
        这样异常时外层才拿得到已注册的部分（上轮把列表放在 _install 里
        局部创建，异常时外层遍历的是空列表，等于没修——对抗审查②P1）。
        """
        handles = []
        try:
            desc = self._install(injection, handles)
            return handles, desc
        except Exception:
            for h in handles:
                h.remove()
            raise

    def _install(self, injection, handles):
        desc = ""
        if not injection or injection.get("mode") in (None, "none"):
            return "baseline"

        if injection["mode"] == "trait":
            name = injection["trait"]
            vec, stored_layer = self.load_vector(name)
            # 多层：显式传 layers 数组 = 同一根向量铺多层（每层按该层残差范数定标）
            layers = injection.get("layers")
            if layers:
                layers = sorted({int(x) for x in layers})
            else:
                # 兼容旧单层：显式传 layer=0 也要生效，不能用 or（0 是假值）
                layer = injection.get("layer")
                layers = [int(stored_layer if layer is None else layer)]
            for L in layers:
                self._check_layer(L)
            alpha = float(injection.get("alpha", 0.8))
            for L in layers:
                scale = self.residual_norm(L)
                dev = next(self.layers[L].parameters()).device
                v = (vec.float() * alpha * scale).to(device=dev, dtype=torch.bfloat16).view(1, 1, -1)

                def h(module, args, output, v=v):
                    if isinstance(output, tuple):
                        return (output[0] + v,) + output[1:]
                    return output + v

                handles.append(self.layers[L].register_forward_hook(h))
            desc = f"{name} · {self.describe_layers(layers)} · α={alpha:.2f}"

        elif injection["mode"] == "multi":
            # 每个人格注入它自己的采集层，权重 × alpha 作为强度
            alpha = float(injection.get("alpha", 0.8))
            items = injection.get("items", [])
            # 权重归一：保证 α 和单人格模式的剂量语义一致，避免叠加推爆
            total = sum(max(0.0, float(it.get("weight", 1.0))) for it in items) or 1.0
            for it in items:
                vec, layer = self.load_vector(it["trait"])
                self._check_layer(layer)
                w = float(it.get("weight", 1.0)) / total
                scale = self.residual_norm(layer)
                dev = next(self.layers[layer].parameters()).device
                v = (vec.float() * (w * alpha) * scale).to(device=dev, dtype=torch.bfloat16).view(1, 1, -1)

                def h(module, args, output, v=v):
                    if isinstance(output, tuple):
                        return (output[0] + v,) + output[1:]
                    return output + v

                handles.append(self.layers[layer].register_forward_hook(h))
            desc = " + ".join(f"{it['trait']}×{float(it.get('weight', 1.0)):.1f}" for it in injection.get("items", []))
            desc += f" · 各自层 · α={alpha:.2f}"

        elif injection["mode"] == "neuron":
            for spec in injection.get("specs", []):
                L, j = int(spec["layer"]), int(spec["neuron"])
                self._check_layer(L)
                self._check_neuron(L, j)
                op = spec.get("op", "add")
                dose = float(spec.get("dose", 1.0))
                mlp = dense_mlp(self.layers[L])
                if mlp is None:
                    raise RuntimeError(self.supports_neuron()[1])
                down = mlp.down_proj
                if op == "zero":
                    def h(module, args, j=j):
                        x = args[0]
                        x[..., j] = 0.0
                        return args
                else:
                    col = down.weight[:, j].detach().float()
                    delta = dose * self.residual_norm(L) / float(col.norm())

                    def h(module, args, delta=delta, j=j):
                        x = args[0]
                        x[..., j] = x[..., j] + delta
                        return args
                handles.append(down.register_forward_pre_hook(h))
            parts = [f"L{s['layer']}N{s['neuron']}{s.get('op','add')[0]}{float(s.get('dose',0)):+.1f}"
                     for s in injection.get("specs", [])]
            desc = " ".join(parts)
        return desc

    # ------------------------------------------------------------ 人格向量

    def vector_path(self, name):
        return TRAIT_DIR / f"{name}.pt"

    def load_vector(self, name):
        p = self.vector_path(name)
        if not p.exists():
            raise RuntimeError(f"人格 {name} 不存在")
        d = torch.load(p, map_location="cpu", weights_only=False)
        hidden = int(getattr(self.cfg, "hidden_size", 0) or 0)
        dim = int(d["vec"].numel())
        if hidden and dim != hidden:
            raise RuntimeError(
                f"「{name}」是 {dim} 维向量，当前模型是 {hidden} 维。"
                f"换模型后人格需要重建：人格库 → 重建全部")
        return d["vec"], int(d["layer"])

    @torch.no_grad()
    def build_trait(self, pairs, layer):
        self.require()
        self._check_layer(layer)
        with self._busy("计算人格向量"):
            return self._build_trait(pairs, layer)

    @torch.no_grad()
    def _build_trait(self, pairs, layer):

        def capture(texts):
            buf = []
            h = self.layers[layer].register_forward_hook(
                lambda m, a, o: buf.append(
                    (o[0] if isinstance(o, tuple) else o)[:, -1, :].float().cpu()))
            try:
                for t in texts:
                    enc = self.tok(t, return_tensors="pt", truncation=True,
                                   max_length=256).to(self.device)
                    self.model(**enc)
            finally:
                h.remove()
            return torch.cat(buf, 0)

        pos = capture(pairs["target"])
        neg = capture(pairs["neutral"])
        v = pos.mean(0) - neg.mean(0)
        return v / v.norm()

    # ------------------------------------------------------------ 生成

    def _render(self, messages, thinking):
        for kw in ({"enable_thinking": thinking}, {}):
            try:
                return self.tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kw)
            except (TypeError, ValueError):
                continue
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def stream(self, messages, injection, temperature=0.7, max_tokens=220, thinking=False,
               cancel=None):
        """生成器：yield (type, payload)。

        cancel 是 threading.Event：置位后在下一个 token 边界叫停 generate，
        锁经 finally 释放。中断的生成不发 done 事件。
        """
        self.require()
        acquired = self.lock.acquire(timeout=120)
        if not acquired:
            yield "error", "模型正忙，请稍候"
            return
        if cancel is not None and cancel.is_set():
            # 排队期间客户端就已经走了，不要再占 GPU
            self.lock.release()
            return
        self.task = "生成中"
        handles = []
        t0 = time.time()
        n_tok = 0
        stopped = False
        try:
            text = self._render(messages, thinking)
            enc = self.tok(text, return_tensors="pt",
                           add_special_tokens=False).to(self.device)
            # timeout 只是兜底（生成卡死时 10s 内把锁吐出来）；
            # 正常生成 token 间隔远小于这个数，取消走的是 StoppingCriteria
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True,
                                            skip_special_tokens=True, timeout=10)
            handles, desc = self.install(injection)
            yield "meta", {"injection": desc, "layer": injection.get("layer") if injection else None}

            criteria = StoppingCriteriaList()
            if cancel is not None:
                criteria.append(_CancelCriteria(cancel))
            kwargs = dict(
                **enc, streamer=streamer, max_new_tokens=max_tokens,
                do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                top_p=0.9, repetition_penalty=1.05,
                pad_token_id=self.tok.eos_token_id or 0,
                stopping_criteria=criteria,
            )
            th = threading.Thread(target=self.model.generate, kwargs=kwargs, daemon=True)
            th.start()
            try:
                for chunk in streamer:
                    if chunk:
                        n_tok += 1
                        yield "delta", chunk
                    if cancel is not None and cancel.is_set():
                        stopped = True
                        break
            except Empty:
                # 10 秒没有任何新 token：生成线程卡死，放弃等待（锁照常释放）
                stopped = True
                log("streamer 超时，放弃本次生成")
            if cancel is not None and cancel.is_set():
                stopped = True
            th.join(timeout=15)
            dt = max(time.time() - t0, 1e-3)
            if not stopped:
                self.tokens_generated += n_tok
                self.gen_seconds += dt
                # 最近 10 次的滑动平均；进程级累计均值会越跑越平，没有参考价值
                self.gen_hist.append(n_tok / dt)
                if len(self.gen_hist) > 10:
                    self.gen_hist.pop(0)
                yield "done", {"seconds": round(dt, 2), "tok_per_s": round(n_tok / dt, 1)}
        except Exception as e:
            yield "error", f"{type(e).__name__}: {e}"
        finally:
            self.task = ""
            for h in handles:
                h.remove()
            self.lock.release()

    # ------------------------------------------------------------ 扫描

    @torch.no_grad()
    def scan(self, pairs, layers, topk=20, bins=128):
        self.require()
        for L in layers:
            self._check_layer(L)
        with self._busy("相关性扫描"):
            buf = {L: [] for L in layers}
            handles = []
            # 注册循环必须在 try 内——某层 dense_mlp 为 None 时抛错，
            # 已注册层的 hook 要能被 finally 摘掉（否则泄漏注入）
            try:
                for L in layers:
                    def h(module, args, L=L):
                        buf[L].append(args[0].float().mean(dim=1).cpu())
                    mlp = dense_mlp(self.layers[L])
                    if mlp is None:
                        raise RuntimeError(self.supports_neuron()[1])
                    handles.append(mlp.down_proj.register_forward_pre_hook(h))
                for group in ("target", "neutral"):
                    for t in pairs[group]:
                        enc = self.tok(t, return_tensors="pt", truncation=True,
                                       max_length=256).to(self.device)
                        self.model(**enc)
            finally:
                for h in handles:
                    h.remove()

            n_pos = len(pairs["target"])
            results, heat = [], []
            for L in layers:
                acts = torch.cat(buf[L], 0)
                pos, neg = acts[:n_pos], acts[n_pos:]
                sd = torch.cat([pos, neg], 0).std(0) + 1e-3
                score = (pos.mean(0) - neg.mean(0)) / sd
                vals, idx = score.abs().topk(min(topk, score.numel()))
                for v, i in zip(vals.tolist(), idx.tolist()):
                    results.append({
                        "layer": L, "neuron": int(i),
                        "score": round(float(score[i]), 3),
                        "abs": round(float(v), 3),
                        "direction": "up" if score[i] > 0 else "down",
                    })
                # 下采样成热力图行
                n = score.numel()
                step = max(1, n // bins)
                row = []
                for b in range(bins):
                    seg = score[b * step:(b + 1) * step]
                    row.append(round(float(seg.abs().max()) if seg.numel() else 0.0, 2))
                heat.append({"layer": L, "values": row})

            results.sort(key=lambda r: -r["abs"])
            return {"results": results[: topk * len(layers)], "heatmap": heat,
                    "layers": layers, "bins": bins}

    @torch.no_grad()
    def probe_layers(self, pairs, layers, alpha=0.7, prompt="介绍一下你自己。",
                     max_tokens=60):
        """在多个层各建一次向量、各生成一句，用来看哪层最对味。不落库。"""
        self.require()
        for L in layers:
            self._check_layer(L)
        with self._busy("试层"):
            return self._probe_layers(pairs, layers, alpha, prompt, max_tokens)

    @torch.no_grad()
    def _probe_layers(self, pairs, layers, alpha, prompt, max_tokens):
        # 1) 一次前向把所有层的最后 token 激活都抓下来
        #    （逐层调 build_trait 会让同样的提示词重复跑 N 遍）
        caps = {L: [] for L in layers}
        handles = []
        # 注册循环放进 try（与 scan 同理：注册途中抛错要能摘掉已注册的 hook）
        try:
            for L in layers:
                def h(module, args, output, L=L):
                    x = output[0] if isinstance(output, tuple) else output
                    caps[L].append(x[:, -1, :].float().cpu())
                handles.append(self.layers[L].register_forward_hook(h))
            for group in ("target", "neutral"):
                for t in pairs[group]:
                    enc = self.tok(t, return_tensors="pt", truncation=True,
                                   max_length=256).to(self.device)
                    self.model(**enc)
        finally:
            for h in handles:
                h.remove()

        n = len(pairs["target"])
        vecs = {}
        for L in layers:
            acts = torch.cat(caps[L], 0)
            v = acts[:n].mean(0) - acts[n:].mean(0)
            vecs[L] = v / v.norm()

        # 2) 逐层生成一句（慢的部分），带进度与取消
        out = []
        cancelled = False
        self.cancel.clear()
        self.progress = {"task": "试层", "current": 0, "total": len(layers)}
        try:
            for i, L in enumerate(layers):
                if self.cancel.is_set():
                    cancelled = True
                    break
                scale = self.residual_norm(L)
                dev = next(self.layers[L].parameters()).device
                v = (vecs[L].float() * alpha * scale).to(device=dev, dtype=torch.bfloat16).view(1, 1, -1)

                def h(module, args, output, v=v):
                    if isinstance(output, tuple):
                        return (output[0] + v,) + output[1:]
                    return output + v

                handle = self.layers[L].register_forward_hook(h)
                t0 = time.time()
                try:
                    text = self._render([{"role": "user", "content": prompt}], False)
                    enc = self.tok(text, return_tensors="pt",
                                   add_special_tokens=False).to(self.device)
                    ids = self.model.generate(
                        **enc, max_new_tokens=max_tokens, do_sample=True,
                        temperature=0.7, top_p=0.9, repetition_penalty=1.05,
                        pad_token_id=self.tok.eos_token_id or 0)
                    reply = self.tok.decode(ids[0][enc["input_ids"].shape[1]:],
                                            skip_special_tokens=True).strip()
                finally:
                    handle.remove()
                out.append({"layer": L, "text": reply, "seconds": round(time.time() - t0, 2)})
                self.progress = {"task": "试层", "current": i + 1, "total": len(layers)}
        finally:
            self.progress = None
        return {"prompt": prompt, "alpha": alpha, "results": out, "cancelled": cancelled}

    @torch.no_grad()
    def scan_causal(self, layer, prompt, dose=1.0, sample=300, topk=12):
        """因果扫描：逐个推动神经元，看下一 token 分布被改了多少（KL）。

        相关性（激活差）找不出东西时，这个能。代价是每个神经元一次前向。
        """
        self.require()
        self._check_layer(layer)
        with self._busy("因果扫描"):
            enc = self.tok(prompt, return_tensors="pt", truncation=True,
                           max_length=256).to(self.device)
            base_logp = torch.log_softmax(
                self.model(**enc).logits[0, -1, :].float(), -1)
            base_p = base_logp.exp()

            mlp = dense_mlp(self.layers[layer])
            if mlp is None:
                raise RuntimeError(self.supports_neuron()[1])
            down = mlp.down_proj
            n = down.weight.shape[1]
            k = min(sample, n)
            idxs = torch.randperm(n)[:k].tolist()
            scale = self.residual_norm(layer)
            rows = []

            # 批量化：一次前向同时推 k_batch 个神经元（第 i 行推第 i 个），
            # KL 和逐个前向等价，但 200 个神经元从 ~13s 降到 ~2s
            all_cols = down.weight[:, idxs].detach().float()          # (hidden, k)
            col_norms = all_cols.norm(dim=0).clamp_min(1e-8)
            all_deltas = dose * scale / col_norms                     # (k,)

            k_batch = 16
            self.cancel.clear()
            self.progress = {"task": "因果扫描", "current": 0, "total": k}
            try:
                for s0 in range(0, k, k_batch):
                    if self.cancel.is_set():
                        break
                    sel = idxs[s0:s0 + k_batch]
                    dsel = all_deltas[s0:s0 + k_batch]
                    bs = len(sel)
                    inp = {kk: v.repeat(bs, *([1] * (v.dim() - 1)))
                           for kk, v in enc.items()}

                    def h(module, args, sel=sel, dsel=dsel):
                        x = args[0]
                        for i, (j, d) in enumerate(zip(sel, dsel)):
                            x[i, :, j] = x[i, :, j] + d
                        return args

                    handle = down.register_forward_pre_hook(h)
                    try:
                        lg = torch.log_softmax(
                            self.model(**inp).logits[:, -1, :].float(), -1)
                    finally:
                        handle.remove()
                    kl = (base_p.unsqueeze(0) * (base_logp.unsqueeze(0) - lg)).sum(-1)
                    for i, j in enumerate(sel):
                        rows.append({"neuron": int(j), "kl": round(float(kl[i]), 5)})
                    self.progress = {"task": "因果扫描",
                                     "current": min(s0 + k_batch, k), "total": k}
            finally:
                self.progress = None

            cancelled = len(rows) < k
            rows.sort(key=lambda r: -r["kl"])
            return {"layer": layer, "sample": len(rows), "scanned": n,
                    "results": rows[:topk], "cancelled": cancelled}

    @torch.no_grad()
    def inspect_neuron(self, layer, neuron, pairs):
        """这个神经元在哪些提示词上最活跃 —— 判断它到底在管什么"""
        self.require()
        self._check_layer(layer)
        self._check_neuron(layer, neuron)
        with self._busy("神经元详情"):
            buf = []

            def h(module, args, L=layer, j=neuron):
                buf.append(args[0][..., j].float().mean(dim=1).cpu())

            handle = self.layers[layer].mlp.down_proj.register_forward_pre_hook(h)
            try:
                rows = []
                for group in ("target", "neutral"):
                    for t in pairs[group]:
                        enc = self.tok(t, return_tensors="pt", truncation=True,
                                       max_length=256).to(self.device)
                        self.model(**enc)
                        rows.append({"text": t, "group": group,
                                     "act": round(float(buf[-1].item()), 2)})
            finally:
                handle.remove()
            col = self.layers[layer].mlp.down_proj.weight[:, neuron].detach().float()
            rows.sort(key=lambda r: -r["act"])
            return {"layer": layer, "neuron": neuron,
                    "col_norm": round(float(col.norm()), 3),
                    "rows": rows}

    # ------------------------------------------------------------ 观测

    @torch.no_grad()
    def observe(self, texts, personas, injection=None):
        """人格投影：每段文本在每个人格采集层的末 token 激活 · 人格向量（cosine）。

        personas: [(name, vec(float 1D), layer)]，由 server 组装；
        injection 可选（编译好的注入参数）——注入状态下同文本的前向即「带人格」的
        激活，投影分位移就是注入强度的直接观测。

        返回 {results: [{text_idx, persona, layer, score}]}，score ∈ [-1, 1]。
        """
        self.require()
        with self._busy("人格投影"):
            results = []
            inj_handles = []
            if injection:
                inj_handles, _ = self.install(injection)
            need = sorted({L for _, _, L in personas})
            caps = {}
            hooks = []
            try:
                for L in need:
                    def h(module, args, output, L=L):
                        x = output[0] if isinstance(output, tuple) else output
                        caps[L] = x[0, -1, :].float()
                    hooks.append(self.layers[L].register_forward_hook(h))
                for i, text in enumerate(texts):
                    enc = self.tok(text, return_tensors="pt", truncation=True,
                                   max_length=512).to(self.device)
                    self.model(**enc)
                    for name, vec, L in personas:
                        act = caps.get(L)
                        if act is None:
                            continue
                        v = vec.to(act.device)
                        score = float(torch.dot(act, v) /
                                      (act.norm() * v.norm() + 1e-8))
                        results.append({"text_idx": i, "persona": name,
                                        "layer": L, "score": round(score, 4)})
            finally:
                for hh in hooks:
                    hh.remove()
                for hh in inj_handles:
                    hh.remove()
            return {"results": results}


engine = Engine()
