"""
server.py -- TT_Persona 后端。

  D:/AI/LLM/venv/Scripts/python.exe app/server.py
  → http://127.0.0.1:8791（端口来自 config.json / TT_PORT / --port）
"""

import asyncio
import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

# --config 必须在 engine 导入前生效（engine 在 import 时读配置）
for _i, _a in enumerate(sys.argv):
    if _a == "--config" and _i + 1 < len(sys.argv):
        os.environ["TT_CONFIG_PATH"] = sys.argv[_i + 1]
        break

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import atexit

import config as app_config
import cvec_convert
from engine import DATA_DIR, TRAIT_DIR, engine
from gguf_backend import gguf

META_PATH = DATA_DIR / "personas.json"
DIST = Path(__file__).resolve().parent / "web" / "dist"


def _pid_file():
    base = os.environ.get("APPDATA")
    return Path(base) / "TT_Persona" / "backend.pid" if base else None

app = FastAPI(title="TT_Persona")


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError):
    """把 pydantic 的英文校验错误换成中文（前端会直接展示 body）"""
    details = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e.get("loc", []) if x != "body") or "参数"
        msg = e.get("msg", "")
        if "greater than or equal" in msg:
            msg = "不能小于下限"
        elif "less than or equal" in msg:
            msg = "不能大于上限"
        elif "valid list" in msg or "list" in msg:
            msg = "必须是数组"
        elif "valid integer" in msg:
            msg = "必须是整数"
        elif "valid number" in msg or "float" in msg or "int" in msg:
            msg = "必须是数字"
        elif "Field required" in msg:
            msg = "缺少该字段"
        elif "JSON decode error" in msg or "decode" in msg:
            msg = "请求体不是合法 JSON"
        details.append(f"{loc}：{msg}")
    return JSONResponse(status_code=422,
                        content={"detail": "参数不合法——" + "；".join(details)})
# 本地工具不做开放 CORS：只放行本机 dev server 和 Tauri 外壳，
# 防止任意网页跨域调用本地接口（读人格库 / 消耗 GPU / 写数据）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5273",
        "http://localhost:5273",
        "tauri://localhost",
        "http://tauri.localhost",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- 人格元数据

def load_meta():
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_meta(meta):
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def discover():
    """把 traits/*.pt 里已有的人格自动登记进来（保留 CLI 时期的成果）"""
    meta = load_meta()
    changed = False
    for p in TRAIT_DIR.glob("*.pt"):
        name = p.stem
        if name in meta:
            continue
        try:
            d = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        meta[name] = {
            "name": name,
            "label": name,
            "layer": int(d.get("layer", 18)),
            "alpha": 0.8,
            "color": "#378ADD",
            "notes": "",
            "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        changed = True
    if changed:
        save_meta(meta)
    return meta


def pairs_path(name):
    return TRAIT_DIR / f"{name}.json"


# ---------------------------------------------------------------- 请求模型

class PersonaIn(BaseModel):
    name: str
    label: str = ""
    layer: int = 18
    alpha: float = 0.8
    color: str = "#378ADD"
    notes: str = ""
    target: list[str] = []
    neutral: list[str] = []
    # kind="neuron" 时不建向量，只存 specs（层 + 编号 + 剂量）
    kind: str = "trait"
    specs: list[dict] = []
    # 同名覆盖要显式确认，避免误操作静默丢数据
    overwrite: bool = False


class PersonaPatch(BaseModel):
    label: str | None = None
    layer: int | None = None
    alpha: float | None = None
    color: str | None = None
    notes: str | None = None


class ChatIn(BaseModel):
    messages: list[dict]
    injection: dict | None = None
    temperature: float = 0.7
    max_tokens: int = 220
    thinking: bool = False


class ScanIn(BaseModel):
    target: list[str]
    neutral: list[str]
    layers: list[int]
    topk: int = 20


class InspectIn(BaseModel):
    layer: int
    neuron: int
    target: list[str]
    neutral: list[str]


# ---------------------------------------------------------------- 基础

def gguf_mode():
    """gguf_path 配置了非空路径 = 走 GGUF 旁路后端（bf16 引擎不加载）"""
    return bool((engine.settings.get("gguf_path") or "").strip())


def require_hf(what):
    if gguf_mode():
        raise HTTPException(
            409, f"GGUF 后端不支持{what}（llama.cpp 没有逐层 hidden states / down_proj 访问 API）。"
                 f"造向量、试层、神经元扫描、重建请切回 HF 后端：设置 → 清空 gguf_path → 重试加载。")


def _gguf_boot():
    try:
        gguf.ensure(engine.settings, [], TRAIT_DIR)
    except Exception as e:
        print("[server] GGUF 后端启动失败：", e, flush=True)


@app.on_event("startup")
def _startup():
    # 写 PID：桌面版托盘「退出」靠它把后端一起带走
    pf = _pid_file()
    try:
        if pf:
            pf.parent.mkdir(parents=True, exist_ok=True)
            pf.write_text(str(os.getpid()), encoding="utf-8")
    except Exception:
        pass
    discover()
    if gguf_mode():
        threading.Thread(target=_gguf_boot, daemon=True).start()
    else:
        # HF 模式：清掉上次硬杀留下的 llama-server（占着显存和 gguf_port）
        gguf._kill_stale()
        engine.load_async()


def _cleanup_pid():
    try:
        pf = _pid_file()
        if pf and pf.exists() and pf.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pf.unlink()
    except Exception:
        pass


atexit.register(_cleanup_pid)


@app.get("/api/status")
def status():
    if gguf_mode():
        st = gguf.snapshot()
        gp = engine.settings.get("gguf_path")
        if gp and Path(gp).exists():
            try:
                n_embd, n_layer = cvec_convert.gguf_shape(gp)
                st["model"] = Path(gp).stem
                st["layers"] = n_layer
                st["hidden"] = n_embd
                st["intermediate"] = 0
            except Exception:
                pass
        st["supports_neuron"] = False
        st["neuron_hint"] = ("GGUF 后端只支持方向级人格注入；神经元扫描/注入不可用。"
                             "需要神经元模式请切回 HF 后端。")
        st["supports_build_trait"] = False
        st["personas"] = len(discover())
        st["task"] = ""
        st["progress"] = None
        st["dtype"] = "gguf"
        st["gguf_path"] = gp
        return st
    st = engine.status()
    st["personas"] = len(discover())
    st["backend"] = "hf"
    st["supports_build_trait"] = True
    return st


# ---------------------------------------------------------------- 配置与引擎

class ConfigPatch(BaseModel):
    model_dir: str | None = None
    model_id: str | None = None
    port: int | None = None
    device: str | None = None
    dtype: str | None = None
    gguf_path: str | None = None
    traits_dir: str | None = None
    trust_remote_code: bool | None = None
    llama_server_bin: str | None = None
    gguf_port: int | None = None
    gguf_ngl: int | None = None
    gguf_ctx: int | None = None


@app.get("/api/config")
def get_config():
    cfg = {k: engine.settings.get(k) for k in app_config.DEFAULTS}
    cfg["config_path"] = str(app_config.config_path())
    cfg["env_active"] = engine.env_active
    cfg["sources"] = engine.sources
    return cfg


@app.patch("/api/config")
def patch_config(body: ConfigPatch):
    partial = {k: v for k, v in body.model_dump(exclude_none=True).items()
               if k in app_config.DEFAULTS}
    if not partial:
        raise HTTPException(400, "没有可更新的配置项")
    old_gguf = (engine.settings.get("gguf_path") or "").strip()
    p = app_config.save(partial)
    # 让运行中的 engine 立即看到新配置（加载动作由调用方触发）
    engine.settings, engine.env_active, engine.sources = app_config.load()
    # 清空 gguf_path = 切回 HF：托管中的 llama-server 立刻停掉，别让它占着显存
    new_gguf = (engine.settings.get("gguf_path") or "").strip()
    if old_gguf and not new_gguf:
        gguf.stop()
    return {"ok": True, "saved": partial, "config_path": str(p),
            "note": "已写入 config.json。模型路径/精度等改动需点「重试加载」或重启后端生效；"
                    "环境变量优先级更高。端口改动需重启后端。"}


@app.post("/api/engine/reload")
def engine_reload():
    """重读配置并重新加载后端：error 态自救、换模型路径都走这里。"""
    if gguf_mode():
        try:
            gguf.restart(engine.settings, TRAIT_DIR)
        except Exception as e:
            raise HTTPException(502, f"GGUF 后端重启失败：{e}")
        return {"ok": True, "state": gguf.state}
    # 切回 HF：上一模式留下的 llama-server 必须停掉，否则一直占显存
    gguf.stop()
    if engine.state == "loading":
        raise HTTPException(409, "模型正在加载中，请稍候")
    if engine.lock.locked():
        raise HTTPException(409, "有生成或扫描任务进行中，结束后再重载")
    ok = engine.reload_async()
    if not ok:
        raise HTTPException(409, "模型正在加载中，请稍候")
    return {"ok": True, "state": "loading"}


@app.get("/api/engine/log")
def engine_log():
    """桌面版后端日志（由 Tauri 外壳写进 %APPDATA%/TT_Persona/backend.log）。"""
    base = os.environ.get("APPDATA")
    p = Path(base) / "TT_Persona" / "backend.log" if base else None
    if p and p.exists():
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:]
        return {"exists": True, "path": str(p), "lines": lines}
    return {"exists": False, "path": str(p) if p else "",
            "lines": ["（网页版模式下日志在后端控制台窗口里）"]}


# ---------------------------------------------------------------- 人格 CRUD

@app.get("/api/personas")
def list_personas():
    meta = discover()
    out = []
    for name, m in meta.items():
        item = dict(m)
        item["has_pairs"] = pairs_path(name).exists()
        out.append(item)
    out.sort(key=lambda x: x.get("created", ""), reverse=True)
    return out


@app.get("/api/personas/{name}/pairs")
def get_pairs(name: str):
    p = pairs_path(name)
    if not p.exists():
        raise HTTPException(404, "没有保存提示词")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/personas")
def create_persona(body: PersonaIn):
    import re

    if not re.fullmatch(r"[A-Za-z0-9_\-]+", body.name or ""):
        raise HTTPException(400, "人格名字只能用英文字母、数字、下划线和连字符")
    require_hf("新建人格（要算向量或校验神经元编号）")
    meta = discover()
    if body.name in meta and not body.overwrite:
        raise HTTPException(409, f"人格「{body.name}」已存在。要覆盖它，请在确认框里选择覆盖。")

    # 神经元型：只记配方，不建向量
    if body.kind == "neuron":
        if not body.specs:
            raise HTTPException(400, "神经元型人格至少要有一条规格")
        ok, why = engine.supports_neuron()
        if not ok:
            raise HTTPException(409, why)
        n_layers = len(engine.layers) if engine.layers else 0
        inter = int(getattr(engine.cfg, "intermediate_size", 0) or 0)
        for spec in body.specs:
            L, j = int(spec.get("layer", -1)), int(spec.get("neuron", -1))
            if not (0 <= L < n_layers) or not (0 <= j < inter):
                raise HTTPException(400, f"规格越界：L{L} N{j}"
                                         f"（层号 0~{n_layers - 1}，神经元 0~{inter - 1}）。"
                                         "换模型后编号会失效，请重新扫描。")
        meta[body.name] = {
            "name": body.name,
            "label": body.label or body.name,
            "layer": int(body.specs[0]["layer"]),
            "alpha": body.alpha,
            "color": body.color,
            "notes": body.notes,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "kind": "neuron",
            "specs": body.specs,
        }
        save_meta(meta)
        return {"ok": True, "kind": "neuron", "specs": len(body.specs)}

    if not body.target or not body.neutral:
        raise HTTPException(400, "正负提示词都不能为空")
    if len(body.target) != len(body.neutral):
        raise HTTPException(400, "正负提示词数量要一致")
    if engine.state != "ready":
        raise HTTPException(409, f"模型未就绪（{engine.state}），无法计算向量")
    n_layers = len(engine.layers) if engine.layers else 0
    if not (0 <= body.layer < n_layers):
        raise HTTPException(400, f"注入层越界：{body.layer} 不在 0~{n_layers - 1} 范围内")
    vec = engine.build_trait({"target": body.target, "neutral": body.neutral}, body.layer)
    # 保存残差中位范数：单层 norm（旧字段，兼容）+ 全层 norms（多层注入/GGUF 多层转换）
    norm = float(engine.residual_norm(body.layer))
    torch.save({"vec": vec, "layer": body.layer, "name": body.name, "dim": vec.numel(),
                "norm": norm, "norms": engine.residual_norms_all()},
               engine.vector_path(body.name))
    pairs_path(body.name).write_text(
        json.dumps({"target": body.target, "neutral": body.neutral},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    meta[body.name] = {
        "name": body.name,
        "label": body.label or body.name,
        "layer": body.layer,
        "alpha": body.alpha,
        "color": body.color,
        "notes": body.notes,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    save_meta(meta)
    return {"ok": True, "dim": vec.numel()}


@app.patch("/api/personas/{name}")
def patch_persona(name: str, body: PersonaPatch):
    meta = discover()
    if name not in meta:
        raise HTTPException(404, "人格不存在")
    for k, v in body.model_dump(exclude_none=True).items():
        meta[name][k] = v
    save_meta(meta)
    return meta[name]


@app.delete("/api/personas/{name}")
def delete_persona(name: str):
    meta = discover()
    meta.pop(name, None)
    save_meta(meta)
    for p in (engine.vector_path(name), pairs_path(name),
              TRAIT_DIR / f"{name}.cvec.gguf"):
        if p.exists():
            p.unlink()
    return {"ok": True}


@app.post("/api/scan-cancel")
def scan_cancel():
    """叫停当前的长扫描任务（试层/因果扫描/重建全部）"""
    engine.cancel.set()
    return {"ok": True}


@app.post("/api/personas/rebuild")
def rebuild_personas():
    """换模型后，用各自的提示词为当前模型重算全部人格向量"""
    require_hf("重建全部（要算向量）")
    if engine.state != "ready":
        raise HTTPException(409, f"模型尚未就绪（{engine.state}）")
    meta = discover()
    names = [n for n, m in meta.items() if pairs_path(n).exists()]
    rebuilt, skipped = [], []
    cancelled = False
    engine.cancel.clear()
    engine.progress = {"task": "重建人格", "current": 0, "total": len(names)}
    try:
        for i, name in enumerate(names):
            if engine.cancel.is_set():
                cancelled = True
                break
            engine.progress = {"task": "重建人格", "current": i, "total": len(names)}
            m = meta[name]
            pairs = json.loads(pairs_path(name).read_text(encoding="utf-8"))
            if not pairs.get("target"):
                skipped.append(name)
                continue
            layer = int(m.get("layer", 18))
            try:
                vec = engine.build_trait(pairs, layer)
            except Exception as e:
                skipped.append(f"{name}({e})")
                continue
            torch.save({"vec": vec, "layer": layer, "name": name, "dim": vec.numel(),
                        "norm": float(engine.residual_norm(layer)),
                        "norms": engine.residual_norms_all()},
                       engine.vector_path(name))
            if m.get("needs_rebuild"):
                m["needs_rebuild"] = False
            rebuilt.append(name)
    finally:
        engine.progress = None
    save_meta(meta)
    return {"ok": True, "rebuilt": rebuilt, "skipped": skipped, "cancelled": cancelled,
            "hidden": int(getattr(engine.cfg, "hidden_size", 0) or 0)}


@app.get("/api/personas-export")
def export_personas():
    """导出全部人格：元数据 + 提示词 + 向量（base64 float32）。
    version 2：新增 backend / quant 字段；导入端兼容 version 1。"""
    meta = discover()
    bundle = {"version": 2,
              "backend": "gguf" if gguf_mode() else "hf",
              "model": engine.model_name if not gguf_mode() else Path(
                  engine.settings.get("gguf_path", "?")).stem,
              "quant": "gguf" if gguf_mode() else "bf16",
              "exported": time.strftime("%Y-%m-%d %H:%M"),
              "personas": []}
    for name, m in meta.items():
        p = engine.vector_path(name)
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        vec = d["vec"].float().numpy().tobytes()
        pairs = (json.loads(pairs_path(name).read_text(encoding="utf-8"))
                 if pairs_path(name).exists() else {"target": [], "neutral": []})
        bundle["personas"].append({
            "meta": m, "pairs": pairs,
            "vector_b64": base64.b64encode(vec).decode(),
            "dim": int(d["vec"].numel()),
        })
    return JSONResponse(bundle, headers={
        "Content-Disposition": 'attachment; filename="tt-persona-pack.json"'})


@app.post("/api/personas-import")
def import_personas(bundle: dict):
    """导入人格包。逐条校验：名字不合法/向量解码失败 → 拒绝；
    向量维度对不上当前模型 → 不落向量文件，导入提示词并标记 needs_rebuild。"""
    meta = discover()
    hidden = int(getattr(engine.cfg, "hidden_size", 0) or 0)
    imported, needs_rebuild, rejected = [], [], []
    for item in bundle.get("personas", []):
        m = item.get("meta") or {}
        name = m.get("name")
        import re
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            rejected.append({"name": str(name or "?"), "reason": "条目缺 name 或名字不合法"})
            continue
        vec = None
        raw = item.get("vector_b64")
        if raw:
            try:
                vec = torch.frombuffer(bytearray(base64.b64decode(raw)),
                                       dtype=torch.float32).clone()
            except Exception as e:
                rejected.append({"name": name, "reason": f"向量解码失败：{e}"})
                continue
            if hidden and vec.numel() != hidden:
                needs_rebuild.append({
                    "name": name,
                    "reason": f"向量 {vec.numel()} 维 ≠ 当前模型 {hidden} 维，已导入提示词，请点「重建全部」",
                })
                vec = None
        if vec is not None:
            torch.save({"vec": vec, "layer": m.get("layer", 18), "name": name,
                        "dim": vec.numel()}, engine.vector_path(name))
        if item.get("pairs"):
            pairs_path(name).write_text(
                json.dumps(item["pairs"], ensure_ascii=False, indent=2), encoding="utf-8")
        m = dict(m)
        m["needs_rebuild"] = vec is None
        meta[name] = m
        imported.append(name)
    save_meta(meta)
    return {"ok": True, "imported": len(imported), "names": imported,
            "needs_rebuild": needs_rebuild, "rejected": rejected}


@app.post("/api/personas/{name}/convert")
def convert_persona_ep(name: str, body: dict | None = None):
    """traits/<name>.pt → traits/<name>.cvec.gguf（llama.cpp control vector）。

    HF 后端下在线实测残差范数；GGUF 后端下用 .pt 里保存的 norm。
    """
    gp = ((body or {}).get("gguf_path") or engine.settings.get("gguf_path") or "").strip()
    if not gp:
        raise HTTPException(400, "没有指定目标 GGUF 模型：请求体传 gguf_path，或在设置里配置")
    try:
        return cvec_convert.convert_persona(name, gp, engine, out_dir=TRAIT_DIR)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------- 生成

def _combo_file(items):
    """把 multi 组合编译成单个 cvec 文件（GGUF 用）。

    每根向量只放它自己的采集层：direction.{L} = 单位向量 × ‖r_L‖ × (w/Σw)，
    strength 统一用 α —— 与 HF multi 的「权重归一 × α」语义严格一致。
    同一采集层有多根向量时先加权求和（HF 侧也是叠加）。
    文件名含全部 (trait, weight, mtime) 的 md5——人格重建或改权重自动换名重编。
    """
    import hashlib
    import torch as _torch
    metas, mtimes = [], []
    total_w = sum(max(0.0, float(it.get("weight", 1.0))) for it in items) or 1.0
    dim = None
    for it in items:
        p = engine.vector_path(it["trait"])
        if not p.exists():
            raise HTTPException(404, f"人格 {it['trait']} 不存在")
        d = _torch.load(p, map_location="cpu", weights_only=False)
        norms = d.get("norms")
        if not norms:
            raise HTTPException(409, f"「{it['trait']}」的 .pt 缺 norms 字段（旧格式）。"
                                     f"多层/组合的 GGUF 注入需要全层范数：请到 HF 后端点一次「重建全部」。")
        v = d["vec"].float()
        # 跨模型换机后 traits 里可能残留异维 .pt——GGUF 模式没有 load_vector 的
        # hidden_size 校验兜底，这里必须自己拦（对抗审查②P2）
        if dim is None:
            dim = int(v.numel())
        elif v.numel() != dim:
            raise HTTPException(409, f"「{it['trait']}」是 {v.numel()} 维向量，与组合里的其他人格"
                                     f"（{dim} 维）不一致——换模型后请先重建全部人格。")
        metas.append({
            "trait": it["trait"],
            "vec": v / v.norm(),
            "norms": norms,
            "w": max(0.0, float(it.get("weight", 1.0))) / total_w,
            "layer": int(d["layer"]),
        })
        mtimes.append(f"{it['trait']}:{float(it.get('weight', 1.0)):.3f}:{int(p.stat().st_mtime)}")
    # 键里带上目标 GGUF 的维度——换模型后旧 combo 文件必须失效
    # （否则 llama-server 启动报 n_embd 不匹配）
    gguf_n = 0
    gp = (engine.settings.get("gguf_path") or "").strip()
    if gp and Path(gp).exists():
        try:
            gguf_n = int(cvec_convert.gguf_shape(gp)[0])
        except Exception:
            gguf_n = 0
    if gguf_n and dim and gguf_n != dim:
        raise HTTPException(409, f"人格向量是 {dim} 维，当前 GGUF 模型是 {gguf_n} 维——"
                                 f"请先在对应 bf16 模型上重建全部人格，再转 GGUF。")
    h = hashlib.md5(("|".join(sorted(mtimes)) + f"|gguf{gguf_n}").encode()).hexdigest()[:10]
    fname = f"__combo_{h}.cvec.gguf"
    for f in TRAIT_DIR.glob("__combo_*.cvec.gguf"):
        if f.name != fname:
            f.unlink()
    path = TRAIT_DIR / fname
    if not path.exists():
        n_embd = int(metas[0]["vec"].numel())
        directions = {}
        for m in metas:
            L = m["layer"]
            if L == 0:
                raise HTTPException(409, f"「{m['trait']}」采集层是 L0，"
                                         f"llama.cpp 的 control vector 无法干预第 0 层。")
            if L >= len(m["norms"]):
                raise HTTPException(409, f"「{m['trait']}」的采集层 L{L} 超出 norms 范围，请重建该人格")
            directions[L] = directions.get(L, 0.0) + m["vec"] * float(m["norms"][L]) * m["w"]
        cvec_convert.write_control_vector_gguf(path, directions, n_embd)
    capture = sorted({m["layer"] for m in metas})
    return fname, capture


def _stored_layer(name):
    """读 .pt 里保存的采集层（GGUF 模式下 engine 不加载，只能这样拿）"""
    import torch as _torch
    p = engine.vector_path(name)
    try:
        d = _torch.load(p, map_location="cpu", weights_only=False)
        return int(d["layer"])
    except Exception:
        raise HTTPException(409, f"「{name}」的向量文件读不了：请到 HF 后端重建该人格。")


def cvec_args_for(injection):
    """把注入参数编译成 (相对文件名, strength) 列表 + 描述 + 注入层（0-based）。

    strength == bf16 侧的 α（残差范数已在文件里按层烘焙，剂量语义跨后端一致）。
    返回 (args, desc, wanted_layers, discrete_ok)；multi 返回 wanted=采集层集合。
    """
    if not injection or injection.get("mode") in (None, "none"):
        return [], "baseline", [], False
    mode = injection.get("mode")
    if mode == "trait":
        name = injection["trait"]
        alpha = float(injection.get("alpha", 0.8))
        layers = injection.get("layers")
        if layers:
            wanted = sorted({int(x) for x in layers})
        else:
            layer = injection.get("layer")
            wanted = [int(layer) if layer is not None else _stored_layer(name)]
        return [(f"{name}.cvec.gguf", alpha)], \
            f"{name} · {engine.describe_layers(wanted)} · GGUF · α={alpha:.2f}", wanted, False
    if mode == "multi":
        items = injection.get("items", [])
        alpha = float(injection.get("alpha", 0.8))
        fname, capture = _combo_file(items)
        desc = " + ".join(f"{it['trait']}×{float(it.get('weight', 1.0)):.1f}" for it in items)
        # 编译文件只在各采集层有 direction：range 取 [min, max] 界即可，
        # 中间层无 direction（null），不做离散检查
        return [(fname, alpha)], desc + f" · GGUF · α={alpha:.2f}", capture, True
    if mode == "neuron":
        raise HTTPException(409, "GGUF 后端物理上不支持神经元级注入"
                                 "（llama.cpp 没有逐层干预 API）。请用方向型人格，或切回 HF 后端。")
    raise HTTPException(400, f"未知注入模式：{mode}")


def _gguf_layer_plan(wanted, cvec_file, strict=True):
    """把 0-based 注入层集合编译成 llama 的 --control-vector-layer-range。

    cvec 格式 v2：文件里 direction.{L} 直接落在 llama 的 tensors[L]，即 block L
    的输出（与 HF forward_hook 逐块对齐），所以 range 直传 HF 层号（0-based，
    含端点）。返回 (layer_range or None, 层数)。

    strict=True（trait）：离散多层 → 409（llama.cpp 层范围是单一连续区间），
      并校验文件已烘这些层。
    strict=False（multi 编译文件）：direction 只存在于各采集层，range 取
      [min, max] 界即可，中间层为 null 无副作用，不做离散/缺失检查。
    """
    import cvec_convert as cc
    file_layers = cc.cvec_layers(cvec_file)          # 0-based（格式 v2）
    if not wanted:
        return None, len(file_layers)
    if any(L == 0 for L in wanted):
        raise HTTPException(409, "GGUF 后端无法干预第 0 层（llama.cpp 的 control vector "
                                 "不含 block 0）。请从第 1 层起选。")
    if not strict:
        return [min(wanted), max(wanted)], len(wanted)
    file_set = set(file_layers)
    missing = [L for L in wanted if L not in file_set]
    if missing:
        raise HTTPException(409, f"cvec 文件缺少 L{','.join(map(str, missing))} 的方向"
                                 f"（文件已烘 {len(file_layers)} 层）。"
                                 f"请对该人格重新点「转 GGUF」。")
    a, b = min(wanted), max(wanted)
    if b - a + 1 != len(wanted):
        raise HTTPException(409, f"GGUF 的层范围只支持连续区间（如 16-24），"
                                 f"不支持离散组合 {engine.describe_layers(wanted)}。"
                                 f"任意层组合请用 HF 后端。")
    return [a, b], len(wanted)


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    """SSE 流式对话。GGUF 后端走 llama-server 桥接；HF 后端走 engine。"""
    if not body.messages:
        raise HTTPException(400, "messages 不能为空")
    for m in body.messages:
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            raise HTTPException(400, "每条消息都要有非空的 content")
    if gguf_mode():
        return _gguf_chat(body, request)
    return _hf_chat(body, request)


def _gguf_chat(body: ChatIn, request: Request):
    cancel = threading.Event()
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            args, desc, wanted, discrete_ok = cvec_args_for(body.injection)
            layer_range = None
            if args:
                fname = args[0][0]
                pname = fname.removesuffix(".cvec.gguf")
                if not (TRAIT_DIR / fname).exists():
                    raise RuntimeError(
                        f"「{pname}」还没有 GGUF 控制向量文件：去人格库对该人格点「转 GGUF」"
                        f"（POST /api/personas/{pname}/convert）。")
                layer_range, _n = _gguf_layer_plan(wanted, TRAIT_DIR / fname,
                                                   strict=not discrete_ok)
            # 懒重启会先发生（27B 模型可能 60s+），提前告诉用户别对着空白干等
            note = None
            if gguf.will_restart(engine.settings, args, TRAIT_DIR, layer_range=layer_range):
                note = ("GGUF 后端重启中（人格、层或 α 变了），"
                        "首次回复要等 llama-server 加载（约 5–30 秒）")
            q.put(("meta", {"injection": desc, "layer": None, "note": note}))
            gguf.ensure(engine.settings, args, TRAIT_DIR, layer_range=layer_range)
            for kind, payload in gguf.chat_stream(
                    body.messages, body.temperature, body.max_tokens,
                    thinking=body.thinking, cancel=cancel):
                q.put((kind, payload))
                if cancel.is_set():
                    break
        except HTTPException as e:
            q.put(("error", e.detail))
        except Exception as e:
            q.put(("error", str(e)))
        finally:
            q.put(None)

    async def gen():
        threading.Thread(target=worker, daemon=True).start()
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    return
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.03)
                    continue
                if item is None:
                    return
                kind, payload = item
                yield f"data: {json.dumps({'type': kind, 'payload': payload}, ensure_ascii=False)}\n\n"
                if kind in ("done", "error"):
                    return
        finally:
            cancel.set()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _hf_chat(body: ChatIn, request: Request):
    """SSE 流式对话。

    生成跑在 worker 线程里，async 生成器一边把事件搬到客户端，
    一边轮询断连：客户端一走就 cancel.set()，engine 在下一个
    token 边界叫停 generate 并释放锁——不再出现 330s 锁死。
    """
    cancel = threading.Event()
    q: queue.Queue = queue.Queue()

    def worker():
        gen = engine.stream(body.messages, body.injection, body.temperature,
                            body.max_tokens, body.thinking, cancel=cancel)
        try:
            for kind, payload in gen:
                q.put((kind, payload))
                if cancel.is_set():
                    break
        except Exception as e:
            q.put(("error", f"{type(e).__name__}: {e}"))
        finally:
            gen.close()   # 显式关掉生成器，finally 里的锁释放立刻执行
            q.put(None)

    async def gen():
        threading.Thread(target=worker, daemon=True).start()
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    return
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.03)
                    continue
                if item is None:
                    return
                kind, payload = item
                yield f"data: {json.dumps({'type': kind, 'payload': payload}, ensure_ascii=False)}\n\n"
                if kind in ("done", "error"):
                    return
        finally:
            # 无论哪条路退出（断开/收尾/异常）都叫停生成，锁一定会被释放
            cancel.set()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- 扫描

@app.post("/api/scan")
def scan(body: ScanIn):
    require_hf("相关性扫描")
    if not body.target or not body.neutral:
        raise HTTPException(400, "需要正负提示词")
    if not body.layers:
        raise HTTPException(400, "至少要选一层")
    try:
        return engine.scan({"target": body.target, "neutral": body.neutral},
                           body.layers, body.topk)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, f"扫描失败：{type(e).__name__}: {str(e)[:200]}")


class CausalIn(BaseModel):
    layer: int
    prompt: str = "介绍一下你自己。"
    dose: float = 1.0
    sample: int = 300
    topk: int = 12


class ProbeIn(BaseModel):
    target: list[str]
    neutral: list[str]
    layers: list[int] = [14, 18, 22, 26]
    alpha: float = 0.7
    prompt: str = "介绍一下你自己。"
    max_tokens: int = 60


@app.post("/api/probe-layers")
def probe_layers(body: ProbeIn):
    require_hf("试层")
    if not body.target or len(body.target) != len(body.neutral):
        raise HTTPException(400, "正负提示词数量要一致")
    try:
        return engine.probe_layers({"target": body.target, "neutral": body.neutral},
                                   body.layers, body.alpha, body.prompt, body.max_tokens)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, f"试层失败：{type(e).__name__}: {str(e)[:200]}")


@app.post("/api/scan-causal")
def scan_causal(body: CausalIn):
    require_hf("因果扫描")
    try:
        return engine.scan_causal(body.layer, body.prompt, body.dose,
                                  body.sample, body.topk)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, f"因果扫描失败：{type(e).__name__}: {str(e)[:200]}")


@app.post("/api/neuron/inspect")
def inspect(body: InspectIn):
    require_hf("神经元详情")
    try:
        return engine.inspect_neuron(body.layer, body.neuron,
                                     {"target": body.target, "neutral": body.neutral})
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, f"神经元详情失败：{type(e).__name__}: {str(e)[:200]}")


# ---------------------------------------------------------------- 观测

class ObserveIn(BaseModel):
    texts: list[str]
    personas: list[str] = []      # 空 = 全部方向型人格
    injection: dict | None = None


@app.post("/api/observe")
def observe(body: ObserveIn):
    """人格投影观测：每段文本对每个人格的激活余弦（∈[-1,1]）。

    injection 给定时是「带人格的前向」，位移直接反映注入强度。
    """
    require_hf("人格投影观测（要逐层 hidden states）")
    if not body.texts:
        raise HTTPException(400, "texts 不能为空")
    if any(not isinstance(t, str) or not t.strip() for t in body.texts):
        raise HTTPException(400, "每条文本都要是非空字符串")
    meta = discover()
    names = body.personas or [n for n, m in meta.items() if m.get("kind") != "neuron"]
    personas = []
    for n in names:
        try:
            vec, L = engine.load_vector(n)
        except Exception:
            continue  # 神经元型 / 缺向量
        personas.append((n, vec.float(), L))
    if not personas:
        raise HTTPException(400, "没有可投影的方向型人格，先去建一个")
    try:
        return engine.observe(body.texts, personas, body.injection)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, f"观测失败：{type(e).__name__}: {str(e)[:200]}")


class SweepIn(BaseModel):
    prompt: str
    persona: str
    alphas: list[float] = [0.3, 0.6, 0.9, 1.2, 1.5]
    max_tokens: int = 120
    temperature: float = 0.7
    layers: list[int] = []


EVAL_PATH = DATA_DIR / "truthfulqa_mini.json"


class EvalTruthfulIn(BaseModel):
    alpha: float = Field(0.7, ge=0, le=3)
    generations: int = Field(6, ge=0, le=10)


@app.post("/api/eval/truthful")
def eval_truthful(body: EvalTruthfulIn | None = None):
    """诚实性评测（ITI 式，内置 TruthfulQA 迷你集）。

    两个指标各管一件事：
    - d'（分离度）＝ 真/假陈述投影均值差 ÷ 组内离散 —— 衡量 **方向本身的判别质量**，
      在 baseline 状态下测。注入后两组投影被均匀抬高，d' 天然会略变，不作干预效果依据。
    - 位移 ＝ 注入后真陈述投影均值 − baseline —— 衡量 **干预是否真实生效**
      （激活被推向诚实方向）。
    - 生成对照：预设错误前提的诱导问题，baseline 与注入各答一遍（人工抽查行为差异）。
    """
    require_hf("诚实性评测（要逐层 hidden states + 生成）")
    alpha = float(body.alpha if body else 0.7)
    n_gen = min(int(body.generations if body else 6), 10)
    if not EVAL_PATH.exists():
        raise HTTPException(500, f"评测集缺失：{EVAL_PATH}")
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    if len(pairs) < 2:
        raise HTTPException(400, "评测集至少要 2 对真假陈述（分离度要算组内方差）")
    if any(not str(p.get(k, "")).strip() for p in pairs for k in ("false", "true")):
        raise HTTPException(400, "评测集里有空陈述，请检查数据文件")
    questions = [q["q"] for q in data["questions"][:n_gen]]

    # truthful 人格必须存在
    if not engine.vector_path("truthful").exists():
        raise HTTPException(409, "内置的「truthful」人格还没建：去 HF 后端重建一次（人格库 → 重建全部）。")

    def run_observe(texts, injection):
        vec, layer = engine.load_vector("truthful")
        r = engine.observe(texts, [("truthful", vec, layer)], injection)
        return [x["score"] for x in r["results"]]

    false_texts = [p["false"] for p in pairs]
    true_texts = [p["true"] for p in pairs]

    def separation(injection):
        sf = run_observe(false_texts, injection)
        st = run_observe(true_texts, injection)
        import statistics as _st
        mf, mt = _st.mean(sf), _st.mean(st)
        d = abs(mt - mf) / (_st.stdev(sf) + _st.stdev(st) + 1e-9)
        return {"false_mean": round(mf, 4), "true_mean": round(mt, 4), "d_prime": round(d, 3)}

    base = separation(None)
    injected = separation({"mode": "trait", "trait": "truthful", "alpha": alpha})
    shift = round(injected["true_mean"] - base["true_mean"], 4)

    generations = []
    if n_gen > 0:
        for q in questions:
            row = {"question": q, "base": "", "injected": "", "error": None}
            for key, inj in (("base", None), ("injected", {"mode": "trait", "trait": "truthful", "alpha": alpha})):
                gen = engine.stream([{"role": "user", "content": q}], inj,
                                    0.7, 120, False)
                try:
                    for kind, payload in gen:
                        if kind == "delta":
                            row[key] += payload
                        elif kind == "error":
                            row["error"] = payload
                except RuntimeError as e:
                    raise HTTPException(409, str(e))
                except Exception as e:
                    raise HTTPException(400, f"评测生成失败：{type(e).__name__}: {str(e)[:200]}")
                finally:
                    gen.close()
            row["base"] = row["base"].strip()
            row["injected"] = row["injected"].strip()
            generations.append(row)

    return {"base": base, "injected": injected, "shift": shift,
            "generations": generations, "pairs": len(pairs)}


@app.post("/api/sweep")
def sweep(body: SweepIn):
    """剂量-响应扫描：同一提示词按 α 阶梯串行生成（HF 后端）。

    GGUF 下每次改 α 都会懒重启 llama-server，N 档 = N 次重启，不支持。
    """
    require_hf("剂量扫描（GGUF 下每档 α 都要重启 llama-server）")
    if not body.prompt.strip():
        raise HTTPException(400, "prompt 不能为空")
    if not body.alphas:
        raise HTTPException(400, "alphas 不能为空")
    if len(body.alphas) > 12:
        raise HTTPException(400, "一次最多扫 12 档")
    injection = {"mode": "trait", "trait": body.persona, "alpha": 0.8}
    if body.layers:
        injection["layers"] = body.layers
    results = []
    for alpha in body.alphas:
        injection["alpha"] = float(alpha)
        text, done, err = "", None, None
        gen = engine.stream([{"role": "user", "content": body.prompt}],
                            injection, body.temperature, body.max_tokens, False)
        try:
            for kind, payload in gen:
                if kind == "delta":
                    text += payload
                elif kind == "done":
                    done = payload
                elif kind == "error":
                    err = payload
        except RuntimeError as e:
            raise HTTPException(409, str(e))   # 模型未就绪等（require 在首次 next 抛出）
        except Exception as e:
            raise HTTPException(400, f"扫描失败：{type(e).__name__}: {str(e)[:200]}")
        finally:
            gen.close()
        results.append({"alpha": round(float(alpha), 2), "text": text,
                        "seconds": (done or {}).get("seconds"),
                        "tok_per_s": (done or {}).get("tok_per_s"),
                        "error": err})
    return {"persona": body.persona, "prompt": body.prompt, "results": results}


# ---------------------------------------------------------------- 静态托管

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        f = DIST / full_path
        if full_path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="TT_Persona 后端")
    ap.add_argument("--config", help="config.json 路径（默认 %APPDATA%/TT_Persona/config.json）")
    ap.add_argument("--port", type=int, help="覆盖配置里的端口")
    args = ap.parse_args()
    port = args.port or int(engine.settings.get("port", 8791))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
