"""
config.py -- 统一配置中心。

优先级：环境变量 > config.json > 内置默认。
config.json 放在 %APPDATA%/TT_Persona/（桌面版与网页版共用），
路径可用环境变量 TT_CONFIG_PATH 改（server.py 的 --config 参数走这条路）。
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    # 本地权重目录；空 = 按 model_id 从 HF 在线加载
    "model_dir": "D:/AI/LLM/models/Qwen3.5-4B",
    "model_id": "Qwen/Qwen3.5-4B",
    "port": 8791,
    "device": "cuda",          # cuda | cpu
    "dtype": "bfloat16",       # bfloat16 | float16（只影响数值行为，不省显存）
    "gguf_path": "",           # 非空 = 启用 GGUF 后端（llama-server），跳过 bf16 加载
    "traits_dir": "",          # 空 = 仓库里的 traits/
    "trust_remote_code": True,  # 仅本地目录加载时默认开启
    # ---- GGUF 后端 ----
    "llama_server_bin": "llama-server",  # 可执行文件路径或 PATH 里的名字
    "gguf_port": 8792,                   # llama-server 监听端口
    "gguf_ngl": 999,                     # 卸到 GPU 的层数
    "gguf_ctx": 8192,                    # 上下文长度
}

# 环境变量 → 配置键（存在即覆盖，保持与旧版行为兼容）
ENV_MAP = {
    "TT_MODEL_DIR": "model_dir",
    "TT_MODEL_ID": "model_id",
    "TT_PORT": "port",
    "TT_DEVICE": "device",
    "TT_DTYPE": "dtype",
    "TT_GGUF_PATH": "gguf_path",
    "TT_TRAITS_DIR": "traits_dir",
    "TT_TRUST_REMOTE_CODE": "trust_remote_code",
    "TT_LLAMA_SERVER_BIN": "llama_server_bin",
    "TT_GGUF_PORT": "gguf_port",
    "TT_GGUF_NGL": "gguf_ngl",
    "TT_GGUF_CTX": "gguf_ctx",
}


def config_path():
    p = os.environ.get("TT_CONFIG_PATH")
    if p:
        return Path(p)
    base = os.environ.get("APPDATA") or str(ROOT)
    return Path(base) / "TT_Persona" / "config.json"


def _coerce(key, value):
    if key in ("port", "gguf_port", "gguf_ngl", "gguf_ctx"):
        return int(value)
    if key == "trust_remote_code":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    return value


def load():
    """读配置并返回 (cfg, env_active, sources)。

    env_active 标出哪些键被环境变量盖掉了；sources 记录每个键的来源
    （default/file/env），engine 用它区分「用户显式配置」和「内置默认」。
    """
    cfg = dict(DEFAULTS)
    sources = {k: "default" for k in DEFAULTS}
    p = config_path()
    if p.exists():
        try:
            user = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(user, dict):
                for k, v in user.items():
                    if k in DEFAULTS:
                        cfg[k] = _coerce(k, v)
                        sources[k] = "file"
        except Exception as e:
            print(f"[config] config.json 解析失败（用默认值）：{e}", flush=True)
    env_active = {}
    for env, key in ENV_MAP.items():
        v = os.environ.get(env)
        if v is not None and v != "":
            cfg[key] = _coerce(key, v)
            sources[key] = "env"
            env_active[key] = env
    return cfg, env_active, sources


def save(partial: dict):
    """把增量写回 config.json（保留文件里已有但 DEFAULTS 之外的键不动）。"""
    p = config_path()
    cur = {}
    if p.exists():
        try:
            cur = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(cur, dict):
                cur = {}
        except Exception:
            cur = {}
    for k, v in partial.items():
        if k in DEFAULTS:
            cur[k] = v
    if p.parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def traits_dir():
    cfg, _, _ = load()
    return Path(cfg["traits_dir"]) if cfg.get("traits_dir") else ROOT / "traits"
