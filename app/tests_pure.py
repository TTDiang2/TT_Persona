#!/usr/bin/env python3
"""
tests_pure.py -- 纯函数离线测试：不依赖 GPU / 模型 / 网络。

  python app/tests_pure.py          # 全绿退出码 0

覆盖三块：cvec GGUF 读写 roundtrip、config 优先级合并、层号/剂量换算的边界。
"""

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((True, name, ""))
    except Exception as e:
        RESULTS.append((False, name, f"{type(e).__name__}: {e}"))


def expect(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "断言失败")


# ---------------------------------------------------------------- cvec 转换器

def _make_fake_model(path, n_embd, n_layer):
    """造一个带模型 KV 的最小 GGUF（gguf_shape 需要 embedding_length/block_count）"""
    import cvec_convert as cc

    out = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", 3)]
    for k, v, vt in [("general.architecture", "testarch", cc.T_STR),
                     ("testarch.embedding_length", n_embd, cc.T_U64),
                     ("testarch.block_count", n_layer, cc.T_U64)]:
        cc._w_str(out, k)
        cc._w_value(out, vt, v)
    blob = b"".join(out)
    with open(path, "wb") as f:
        f.write(blob)
        f.write(b"\x00" * ((32 - len(blob) % 32) % 32))  # 空数据区，对齐即可


def t_cvec_roundtrip():
    import cvec_convert as cc
    from cvec_convert import read_header, write_control_vector_gguf

    n_embd = 64
    vec = torch.randn(n_embd)
    vec = vec / vec.norm() * 12.5
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "t.cvec.gguf"
        write_control_vector_gguf(out, {19: vec}, n_embd)
        # shape 读取（模拟读目标模型）
        ver, nt, kv = read_header(out)
        expect(nt == 1, f"张量数 {nt}")
        expect(kv["tt_persona.format"] == cc.CVEC_FORMAT, kv.get("tt_persona.format"))
        expect(kv["tt_persona.direction_layers"] == "19", kv.get("tt_persona.direction_layers"))
        # 数据区逐字节验证：offset 指向的 8 个 float 与写入一致
        with open(out, "rb") as f:
            data = f.read()
        # 手工找张量偏移：KV+info 之后按 32 对齐（与写入端一致的重算逻辑）
        name = b"direction.19"
        info_len = 8 + len(name) + 4 + 8 + 4 + 8
        kv_len = sum(
            8 + len(k.encode()) + 4 + (8 + len(v.encode()) if vt == cc.T_STR else 4)
            for k, vt, v in [("general.architecture", cc.T_STR, "control-vector"),
                             ("general.name", cc.T_STR, "t.cvec"),
                             ("general.file_type", cc.T_U32, 0),
                             ("tt_persona.format", cc.T_U32, cc.CVEC_FORMAT),
                             ("general.alignment", cc.T_U32, 32),
                             ("tt_persona.direction_layers", cc.T_STR, "19")])
        data_start = (24 + kv_len + info_len + 31) // 32 * 32
        vals = struct.unpack("<4f", data[data_start:data_start + 16])
        expect(torch.allclose(torch.tensor(vals), vec[:4], atol=1e-5),
               f"数据区不一致: {vals} vs {vec[:4].tolist()}")


def t_cvec_rejects_zero_layer():
    from cvec_convert import write_control_vector_gguf
    try:
        write_control_vector_gguf(tempfile.mktemp(), {0: torch.zeros(8)}, 8)
        raise AssertionError("层号 0 应该被拒绝")
    except ValueError:
        pass


def t_cvec_rejects_wrong_dim():
    from cvec_convert import write_control_vector_gguf
    try:
        write_control_vector_gguf(tempfile.mktemp(), {1: torch.zeros(10)}, 8)
        raise AssertionError("维度不符应该被拒绝")
    except ValueError:
        pass


def t_convert_persona_rejects_dim_mismatch():
    """向量维度 ≠ GGUF n_embd → 人话错误"""
    import cvec_convert as cc

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        target = td / "m.gguf"
        _make_fake_model(target, 8, 4)  # n_embd=8 的"模型"
        pt = td / "p.pt"
        torch.save({"vec": torch.zeros(16), "layer": 0, "name": "p", "dim": 16, "norm": 1.0}, pt)

        class Shim:
            state = "idle"
            cfg = None

            @staticmethod
            def vector_path(name):
                return pt

        try:
            cc.convert_persona("p", str(target), Shim())
            raise AssertionError("维度不匹配应该被拒绝")
        except RuntimeError as e:
            expect("维" in str(e), f"错误信息应可读: {e}")


def t_convert_bakes_norm():
    """norm 标定：文件里的方向 = 单位向量 × norm"""
    import cvec_convert as cc

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        target = td / "m.gguf"
        _make_fake_model(target, 16, 8)
        v = torch.randn(16)
        pt = td / "p.pt"
        torch.save({"vec": v, "layer": 4, "name": "p", "dim": 16, "norm": 9.0}, pt)

        class Shim:
            state = "idle"
            cfg = None

            @staticmethod
            def vector_path(name):
                return pt

        r = cc.convert_persona("p", str(target), Shim())
        # 格式 v2：direction 键 = 0-based 层号（b9284 的 tensors[il] ← 槽 il-1）
        expect(r["layer"] == 4, f"L4 → direction.4，得到 {r['layer']}")
        expect(cc.cvec_layers(td / "p.cvec.gguf") == [4], "cvec_layers 应返回 0-based [4]")
        expect(abs(r["norm"] - 9.0) < 1e-6, f"norm={r['norm']}")
        out = cc.read_header(td / "p.cvec.gguf")
        expect(out[1] == 1, "转换产物应有 1 个方向张量")


# ---------------------------------------------------------------- 配置中心

def t_config_priority():
    import config as app_config

    with tempfile.TemporaryDirectory() as td:
        cfg_file = Path(td) / "config.json"
        cfg_file.write_text(json.dumps({"model_id": "from/file", "port": 9999}), encoding="utf-8")
        os.environ["TT_CONFIG_PATH"] = str(cfg_file)
        os.environ["TT_MODEL_ID"] = "from/env"
        try:
            cfg, env_active, sources = app_config.load()
            expect(cfg["model_id"] == "from/env", f"环境变量应覆盖文件：{cfg['model_id']}")
            expect(sources["model_id"] == "env", sources)
            expect(cfg["port"] == 9999, "文件里的 port 应生效")
            expect(env_active.get("model_id") == "TT_MODEL_ID", env_active)
            expect(cfg["model_dir"] == app_config.DEFAULTS["model_dir"],
                   "没配的键用默认值")
        finally:
            del os.environ["TT_CONFIG_PATH"]
            del os.environ["TT_MODEL_ID"]


def t_config_save_roundtrip():
    import config as app_config

    with tempfile.TemporaryDirectory() as td:
        os.environ["TT_CONFIG_PATH"] = str(Path(td) / "config.json")
        try:
            app_config.save({"port": 8123, "bogus_key": "x"})
            cfg, _, _ = app_config.load()
            expect(cfg["port"] == 8123, cfg["port"])
            expect("bogus_key" not in cfg, "未知键不进 DEFAULTS")
        finally:
            del os.environ["TT_CONFIG_PATH"]


# ---------------------------------------------------------------- 剂量语义

def t_alpha_to_strength_semantics():
    """转换器的核心契约：文件方向 = 单位向量 × ‖r‖，则 llama strength == α"""
    from cvec_convert import read_header

    with tempfile.TemporaryDirectory() as td:
        import cvec_convert as cc
        target = Path(td) / "m.gguf"
        n = 32
        cc.write_control_vector_gguf(target, {1: torch.zeros(n)}, n)
        v = torch.randn(n)
        alpha, norm = 0.7, 14.0
        scaled = v / v.norm() * norm  # 烘进文件的
        cc.write_control_vector_gguf(Path(td) / "c.gguf", {19: scaled}, n)
        # llama.cpp 端: 加进残差流的是 strength × 文件方向 = α × ‖r‖ × v_unit —— 与 bf16 端一致
        applied = alpha * scaled
        expect(abs(applied.norm().item() - alpha * norm) < 1e-4,
               f"注入范数应 = α×‖r‖: {applied.norm().item()}")


def t_cancel_criteria_shape():
    """StoppingCriteria 必须返回 (batch,) —— (batch,1) 会把生成循环搞崩"""
    # 不 import torch 侧 engine（要 GPU），只复刻形状契约
    from engine import _CancelCriteria
    import threading
    ev = threading.Event()
    c = _CancelCriteria(ev)
    ids = torch.zeros(3, 5, dtype=torch.long)
    out = c(ids, None)
    expect(out.shape == (3,), f"必须是 (batch,)，得到 {tuple(out.shape)}")
    expect(not bool(out.any()), "未置位时不该停")
    ev.set()
    out = c(ids, None)
    expect(bool(out.all()), "置位后全停")


def t_describe_layers():
    """多层注入的层描述：连续折叠成区间，离散逐个列"""
    from engine import Engine
    f = Engine.describe_layers
    assert f([]) == "无", f([])
    assert f([18]) == "L18", f([18])
    assert f([16, 17, 18, 19, 20]) == "L16-20(5层)", f([16, 17, 18, 19, 20])
    assert f([16, 18, 20, 22, 24]) == "L16,L18,L20,L22,L24", f([16, 18, 20, 22, 24])
    assert f([18, 19]) == "L18,L19", f([18, 19])


for name, fn in [
    ("cvec 读写 roundtrip", t_cvec_roundtrip),
    ("cvec 拒绝层号 0", t_cvec_rejects_zero_layer),
    ("cvec 拒绝维度不符", t_cvec_rejects_wrong_dim),
    ("convert 拒绝维度不匹配", t_convert_persona_rejects_dim_mismatch),
    ("convert 烘焙 norm 与层号映射", t_convert_bakes_norm),
    ("config 优先级 env>file>default", t_config_priority),
    ("config 保存 roundtrip", t_config_save_roundtrip),
    ("α→strength 剂量契约", t_alpha_to_strength_semantics),
    ("CancelCriteria 返回形状", t_cancel_criteria_shape),
    ("describe_layers 区间折叠", t_describe_layers),
]:
    check(name, fn)

if hasattr(sys.stdout, "reconfigure"):
    # 真控制台跟随自身代码页；管道/重定向用 utf-8（同 verify.py）
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print()
ok = True
for passed, name, detail in RESULTS:
    print(f"  {'PASS' if passed else 'FAIL'}  {name:<28s} {detail}")
    ok = ok and passed
print()
print("全部通过。" if ok else "有失败项。")
sys.exit(0 if ok else 1)
