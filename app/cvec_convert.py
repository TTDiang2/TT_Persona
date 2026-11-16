"""
cvec_convert.py -- 人格向量 → llama.cpp control vector GGUF 转换器。

GGUF 后端只消费向量：llama-server 用 `--control-vector-scaled 文件:强度` 注入，
不接受神经元级干预（物理上没有 down_proj 访问 API），所以这里是唯一的向量通道。

格式（对齐 llama.cpp b9284 的 common/common.cpp + src/llama-adapter.cpp）：
  - 张量名 `direction.{L}`，L 是 **0-based** 层号（1..n_layer-1；0 非法——
    llama 的 tensors[0] 恒为 null，block 0 不能注入）
  - F32、一维、n_embd 个元素；同一文件里所有方向长度一致
  - 我们在 bf16 侧把向量加在 0-based 第 L 层 block 的输出上（engine.forward_hook）；
    llama.cpp 的 apply() 把文件第 k-1 块写进 tensors[k]（tensors[il] ← 槽 il-1），
    build_cvec 在 block il 输出后加 tensors[il] —— 所以直接写 `direction.{L}`，
    与 HF 侧逐块对齐（这是 cvec 格式 v2；v1 写 direction.{L+1} 会偏一层，
    文件带 tt_persona.format=1 会被拒绝，见 cvec_layers）

剂量语义：文件里写的是 `单位向量 × 残差中位范数(L)`，
于是 llama 侧的 strength 就等于 bf16 侧的 α（相对剂量，跨后端同义）。
"""

import struct
import sys
from pathlib import Path

import torch

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
# 注意：这是 GGUF 元数据值类型枚举。张量类型用的是另一个枚举 ggml_type：
GGML_TYPE_F32 = 0  # ggml.h: GGML_TYPE_F32 = 0（写成 6 会变成 Q5_0，被 llama.cpp 拒收）
ALIGNMENT = 32


# ---------------------------------------------------------------- GGUF 最小读写

def _w_str(out, s):
    b = s.encode("utf-8")
    out.append(struct.pack("<Q", len(b)))
    out.append(b)


def _w_value(out, vtype, value):
    out.append(struct.pack("<I", vtype))
    if vtype == T_STR:
        _w_str(out, value)
    elif vtype == T_U32:
        out.append(struct.pack("<I", value))
    elif vtype == T_U64:
        out.append(struct.pack("<Q", value))
    elif vtype == T_F32:
        out.append(struct.pack("<f", value))
    else:
        raise ValueError(f"不支持的 KV 类型 {vtype}")


def read_header(path):
    """读 GGUF 头：返回 (n_tensors, kv dict)。只扫 KV 区，不碰张量数据。"""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{path} 不是 GGUF 文件")
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        kv = {}

        def r_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def r_value(vtype):
            if vtype == T_STR:
                return r_str()
            if vtype == T_ARR:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                if et == T_STR:
                    return [r_str() for _ in range(cnt)]
                fmt = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I",
                       T_I32: "<i", T_F32: "<f", T_BOOL: "<?", T_U64: "<Q",
                       T_I64: "<q", T_F64: "<d"}[et]
                sz = struct.calcsize(fmt)
                return list(struct.unpack("<" + fmt[-1] * cnt, f.read(sz * cnt)))
            fmt = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I",
                   T_I32: "<i", T_F32: "<f", T_BOOL: "<?", T_U64: "<Q",
                   T_I64: "<q", T_F64: "<d"}[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(n_kv):
            key = r_str()
            kv[key] = r_value(struct.unpack("<I", f.read(4))[0])
    return version, n_tensors, kv


def gguf_shape(path):
    """取 GGUF 模型的 embedding_length / block_count（张量维度校验用）"""
    _, _, kv = read_header(path)
    arch = kv.get("general.architecture")
    if not arch:
        raise RuntimeError(f"{path} 缺少 general.architecture 元数据")
    n_embd = kv.get(f"{arch}.embedding_length")
    n_layer = kv.get(f"{arch}.block_count")
    if not n_embd or not n_layer:
        raise RuntimeError(f"{path} 缺少 {arch}.embedding_length / block_count")
    return int(n_embd), int(n_layer)


def write_control_vector_gguf(out_path, directions, n_embd):
    """写出 control-vector GGUF（格式 v2）。

    directions: {layer_0based: torch.Tensor 或 np.ndarray(float32, [n_embd])}
      层号 0-based（1..n_layer-1；0 非法——llama 的 tensors[0] 恒 null）。
    """
    for L, vec in directions.items():
        if not (1 <= L):
            raise ValueError(f"层号必须 ≥1（0-based，block 0 不能注入），得到 {L}")
        v = torch.as_tensor(vec, dtype=torch.float32).flatten()
        if v.numel() != n_embd:
            raise ValueError(f"direction.{L} 长度 {v.numel()} ≠ n_embd {n_embd}")

    ordered = sorted(directions.items())
    n_tensors = len(ordered)

    # KV 区
    kvs = [
        ("general.architecture", T_STR, "control-vector"),
        ("general.name", T_STR, Path(out_path).stem),
        ("general.file_type", T_U32, 0),  # 0 = 全 F32
        ("general.alignment", T_U32, ALIGNMENT),
        ("tt_persona.format", T_U32, CVEC_FORMAT),
        ("tt_persona.direction_layers", T_STR,
         ",".join(str(L) for L, _ in ordered)),
    ]
    kv_buf = []
    for key, vt, val in kvs:
        _w_str(kv_buf, key)
        _w_value(kv_buf, vt, val)

    # 张量信息区：名字、维度数、每维大小（ne[0] 最内维）、类型、数据偏移
    infos = []
    offset = 0
    for L, vec in ordered:
        name = f"direction.{L}".encode("utf-8")
        info = struct.pack("<Q", len(name)) + name
        info += struct.pack("<I", 1)                    # n_dims
        info += struct.pack("<Q", n_embd)               # ne[0]
        info += struct.pack("<I", GGML_TYPE_F32)        # 张量类型：ggml_type 枚举的 F32
        info += struct.pack("<Q", offset)
        infos.append(info)
        offset += n_embd * 4
        offset = (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    # 头部对齐：张量数据区起点要按 ALIGNMENT 对齐
    header = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", n_tensors),
              struct.pack("<Q", len(kvs))]
    kv_len = sum(len(x) for x in kv_buf)
    info_len = sum(len(x) for x in infos)
    data_start = (8 + 8 + 8 + kv_len + info_len + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    pad = data_start - (8 + 8 + 8 + kv_len + info_len)

    data = bytearray()
    for L, vec in ordered:
        v = torch.as_tensor(vec, dtype=torch.float32).flatten()
        data += v.contiguous().numpy().tobytes()
        while len(data) % ALIGNMENT:
            data.append(0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        for b in header:
            f.write(b)
        for b in kv_buf:
            f.write(b)
        for b in infos:
            f.write(b)
        f.write(b"\x00" * pad)
        f.write(bytes(data))
    return out


# ---------------------------------------------------------------- 人格转换

# cvec 格式版本：
#   1（已废弃）= direction.{L+1}——对 b9284 的 apply()（tensors[il] ← 槽 il-1）
#              来说是「加在 block L+1」+ range 过滤错位，静默注入错层
#   2（现行）   = direction.{L}，L 为 0-based HF 层号（tensors[L] 在 block L 输出，
#              与 HF forward_hook 逐块对齐）；L=0 不可注入（tensors[0] 恒为 null）
CVEC_FORMAT = 2


def cvec_layers(path):
    """读 cvec 文件携带的 0-based 层号列表（server 决定 layer-range 用）。

    旧格式（format=1，索引错位）直接拒绝，引导重转。
    """
    _, _, kv = read_header(path)
    fmt = int(kv.get("tt_persona.format", 1))
    if fmt < CVEC_FORMAT:
        raise RuntimeError(
            f"{Path(path).name} 是旧格式 control vector（层索引错位，注入会偏一层），"
            f"请对该人格重新点「转 GGUF」。")
    s = kv.get("tt_persona.direction_layers", "")
    layers = sorted({int(x) for x in s.split(",") if str(x).strip().isdigit()})
    if not layers:
        raise RuntimeError(f"{path} 缺少 tt_persona.direction_layers 元数据")
    return layers


def convert_persona(name, gguf_path, engine, out_dir=None, norm=None):
    """traits/<name>.pt → traits/<name>.cvec.gguf。

    多层铺法：有全层残差范数（引擎实测或 .pt 的 norms 字段）时铺全部层——
    每层 direction.{L} = 单位向量 × ‖r_L‖（L 为 0-based 层号；llama.cpp 的
    tensors[L] 在 block L 输出处应用，与 HF forward_hook 逐块对齐），llama 侧用
    --control-vector-layer-range 选生效范围，strength 仍 == α。
    旧 .pt 只有单层 norm → 只写采集层（向后兼容）。
    残差范数来源优先级：
      1. 显式传入 norm（CLI 用，单层）
      2. bf16 引擎在线实测全层（engine 就绪且维度一致）
      3. .pt 里保存过的 norms（建人格时记录）
      4. .pt 的单层 norm（旧格式）
    """
    p = engine.vector_path(name) if hasattr(engine, "vector_path") else None
    if p is None or not Path(p).exists():
        raise RuntimeError(f"人格 {name} 不存在（没有 {name}.pt）")
    d = torch.load(p, map_location="cpu", weights_only=False)
    vec = d["vec"].float()
    layer0 = int(d["layer"])          # 0-based，加在 block L 的输出上
    dim = vec.numel()

    if not Path(gguf_path).exists():
        raise RuntimeError(f"GGUF 模型文件不存在：{gguf_path}")
    n_embd, n_layer = gguf_shape(gguf_path)
    if dim != n_embd:
        raise RuntimeError(
            f"「{name}」是 {dim} 维向量，GGUF 模型是 {n_embd} 维（embedding_length）。"
            f"向量跟模型绑定：请先在对应 bf16 模型上重建人格（人格库 → 重建全部），再转换。")
    if layer0 >= n_layer:
        raise RuntimeError(f"注入层 L{layer0} 超出 GGUF 模型层数（{n_layer} 层）")

    vec_unit = vec / vec.norm()
    directions = None
    if norm is None and hasattr(engine, "state") and engine.state == "ready" \
            and engine.cfg is not None \
            and int(getattr(engine.cfg, "hidden_size", 0) or 0) == dim:
        all_norms = engine.residual_norms_all()
        # tensors[L] 对应 block L；L=0 无法注入（llama.cpp tensors[0] 恒为 null）
        directions = {L: vec_unit * float(all_norms[L])
                      for L in range(1, min(len(all_norms), n_layer))}
    if directions is None:
        norms = d.get("norms")
        if isinstance(norms, (list, tuple)) and len(norms) >= 1:
            directions = {L: vec_unit * float(norms[L])
                          for L in range(1, min(len(norms), n_layer))}
    if directions is None:
        if norm is None:
            norm = d.get("norm")
        if norm is None:
            raise RuntimeError(
                f"「{name}」缺少残差范数标定：GGUF 后端下量不到，请切回 HF 后端点一次"
                f"「重建全部」或重新保存该人格。")
        if layer0 == 0:
            raise RuntimeError(
                f"「{name}」的采集层是 L0，llama.cpp 的 control vector 无法干预第 0 层。")
        directions = {layer0: vec_unit * float(norm)}

    out = Path(out_dir or Path(p).parent) / f"{name}.cvec.gguf"
    write_control_vector_gguf(out, directions, n_embd)
    return {"ok": True, "path": str(out), "layer": layer0,
            "layers": sorted(directions.keys()), "multi": len(directions) > 1,
            "n_embd": n_embd, "norm": round(float(directions[layer0].norm()), 3)
            if layer0 in directions else None}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="人格 .pt → llama.cpp control vector GGUF")
    ap.add_argument("pt", help="traits/<name>.pt")
    ap.add_argument("gguf", help="目标 GGUF 模型文件（读 embedding_length 做校验）")
    ap.add_argument("-o", "--out", default=None, help="输出路径（默认同名 .cvec.gguf）")
    ap.add_argument("--norm", type=float, default=None,
                    help="残差中位范数（不传且无 .pt 记录时转换会拒绝）")
    a = ap.parse_args(argv)

    class _Shim:  # 给 convert_persona 一个最小 engine 接口
        state = "idle"
        cfg = None

        @staticmethod
        def vector_path(name):
            return a.pt

    r = convert_persona(Path(a.pt).stem, a.gguf, _Shim, out_dir=Path(a.out).parent if a.out else None,
                        norm=a.norm)
    print("转换完成：", r["path"], f"direction.{r['layer']}  norm={r['norm']}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        # 真控制台跟随自身代码页；管道/重定向用 utf-8（同 verify.py）
        if sys.stdout.isatty():
            sys.stdout.reconfigure(errors="replace")
        else:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
