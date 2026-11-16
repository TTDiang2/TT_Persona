# AGENTS.md

面向 AI 编码代理的操作手册。人类读者请看 [README.md](README.md)。

---

## 0. 这是什么

本地跑的大模型人格干预工具。推理时往残差流里注入一个向量，改变模型的说话风格。Python 后端常驻模型，React 前端单页。

三个核心事实：

1. **模型参数留在文件里，偏置加在计算里。** 人格是一个 `hidden_size` 维的单位向量（4B 是 2560 维，13 KB），每次前向现算成一层偏置。
2. **人格向量是主路径，神经元是备选。** 语气类风格（暧昧、敌对、诗性）弥散在整层里，扫不出单个神经元——只能算方向向量。神经元级（`residual += Δ·down_proj[:, j]`）留给局部行为，且要求每层有 dense `down_proj`。
3. **单卡串行。** 所有前向共用一个 `engine.lock`，并发请求排队。

人格有两类存储，`kind` 字段区分：

| kind | 存什么 | 换模型后 |
|---|---|---|
| `trait`（默认） | `traits/<name>.pt` 向量 + `.json` 提示词 | 用提示词重建即可 |
| `neuron` | 只有 `specs: [{layer, neuron, dose}]` | 编号失效，需重扫 |

---

## 1. 首次接管

```bash
# 1) 依赖（完整步骤见 README「快速开始」）
python -m venv D:/AI/LLM/venv
D:/AI/LLM/venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
D:/AI/LLM/venv/Scripts/python.exe -m pip install transformers accelerate pillow fastapi "uvicorn[standard]" sse-starlette

# 2) 模型（约 8.2 GB）
D:/AI/LLM/venv/Scripts/hf download Qwen/Qwen3.5-4B --local-dir D:/AI/LLM/models/Qwen3.5-4B

# 3) 前端
cd app/web && npm install && npm run build && cd ..

# 4) 起服务（前台阻塞，日志在 stdout）
cd app && D:/AI/LLM/venv/Scripts/python.exe server.py

# 5) 自检（另开一个终端）
D:/AI/LLM/venv/Scripts/python.exe app/verify.py
```

`verify.py` 五项全部 `PASS` 即环境就绪。它只读接口，不改数据。

---

## 2. 仓库地图

| 路径 | 职责 | 什么时候动它 |
|---|---|---|
| `app/engine.py` | bf16 引擎：模型加载、注入、剂量换算、建向量、扫描、流式生成（带取消与进度） | 改干预机制 |
| `app/server.py` | HTTP 层：人格 CRUD、SSE、扫描、导出导入、配置/重载/日志、HF/GGUF 分发、静态托管 | 加接口 |
| `app/config.py` | 统一配置中心：环境变量 > `%APPDATA%/TT_Persona/config.json` > 内置默认 | 加配置项 |
| `app/gguf_backend.py` | GGUF 旁路后端：llama-server 子进程托管 + OpenAI SSE 桥接 | 改 GGUF 后端 |
| `app/cvec_convert.py` | 人格 `.pt` → llama.cpp control vector GGUF 转换器 | 改转换格式 |
| `app/verify.py` | 端到端自检，十一项（附 `--pre` 环境预检） | 加功能后补一项 |
| `app/data/personas.json` | 人格元数据（名字、层、α、颜色、备注） | 调默认参数 |
| `app/data/truthfulqa_mini.json` | 内置诚实评测集（24 对真假陈述 + 10 道诱导题） | 扩充评测集 |
| `app/web/src/App.tsx` | 前端外壳、全局状态 `Ctx`、视图路由（hash）、错误态重试/设置入口 | 改布局/状态 |
| `app/web/src/components/LabView.tsx` | 实验台：人格栏 + 对话 + 参数（停止按钮） | 改对话交互 |
| `app/web/src/components/CompareView.tsx` | 三栏并排（整轮可停止） | 改对比逻辑 |
| `app/web/src/components/LocateView.tsx` | 定位页外壳：在「人格向量 / 单个神经元」两个模式间切换 | 加第三个模式 |
| `app/web/src/components/TraitBuilder.tsx` | 造人格向量：提示词 → 试层（进度/取消）→ 存人格 | 改造人格流程 |
| `app/web/src/components/NeuronScanner.tsx` | 神经元扫描：相关性/因果（批量/取消）+ 配方保存 | 改扫描体验 |
| `app/web/src/components/LibraryView.tsx` | 人格卡片墙、编辑、导入导出、「转 GGUF」 | 改展示 |
| `app/web/src/components/ParamPanel.tsx` | 右侧参数面板（方向/神经元、层、α、温度） | 改参数项 |
| `app/web/src/components/SettingsDialog.tsx` | 设置对话框：模型路径/端口/GGUF、后端日志 | 改配置 UI |
| `app/web/src/lib/api.ts` | API 客户端、SSE 解析、类型定义 | 加接口后同步 |
| `traits/*.pt` | 人格向量（`{vec, layer, name, dim, norm}`），norm 是残差中位范数（GGUF 转换用） | 换模型后重建 |
| `traits/*.json` | 对比提示词（`{target[], neutral[]}`），**与模型无关** | 加人格 |
| `traits/*.cvec.gguf` | 转换出的 control vector（GGUF 后端消费） | 重转 |
| `neuron_steer.py` | 命令行版（chat / sweep / scan / trait；mix 是 chat 的 `--mix` 参数） | 加 CLI 功能 |
| `gguf_meta.py` | 只读 GGUF 头部的独立小工具 | 改 GGUF 诊断 |
| `persona_demo.py` / `tune_persona.py` | 演示与试层的命令行入口 | 改 CLI |
| `app/desktop/` | Tauri 外壳：自绘标题栏、拉起后端、backend.log 滚动日志 | 改窗口行为 |
| `app/promo/` | 宣传片源码：HTML 动画（`promo.html` + `render.mjs`）与真实录屏（`capture.mjs`） | 改宣传片 |
| `app/web/src/components/TitleBar.tsx` | 自绘标题栏，`IS_TAURI` 为真时渲染 | 改窗口控件 |

---

## 3. 环境事实

- Python **3.13**；torch **2.14.1+cu130**（Windows 上 CUDA 轮子最高到此版本，Blackwell sm_120 需要 cu130）
- transformers **5.22.1**；`torchvision` 必装——`AutoProcessor` 加载 Qwen3-VL 系 processor 时依赖它
- 模型 Qwen3.5-4B：**32 层 / hidden 2560 / intermediate 9216 / bf16 占 8.5 GB**（bf16 后端需 12 GB 卡；8 GB 卡走 GGUF）
- 架构特点：混合线性注意力（每 4 层一个 full attention）+ 多模态；层路径是 `model.language_model.layers`
- 注意力实现：加载日志打印 `attn=sdpa`；线性注意力层依赖 `causal_conv1d` / `flash-linear-attention`，未装时回退参考实现（Windows 上不装，见「明确不做」）
- 速度基线（5070 Ti 实测）：bf16 生成 **15–17 tok/s**、因果扫描 **1.3s/200 个**（批量 16/前向）、GGUF Q4_K_M **110–150 tok/s**、断流锁释放 ≤0.3s
- **速度决策（2026-11-15 复审收口）**：bf16 吞吐接受现状——sdpa 已确认，剩余手段（flash-attn / torch.compile / Windows 线性注意力内核）在 Windows+Blackwell 上风险大于收益；速度需求由 GGUF 档承接（约 10×）。不再列为施工项。
- 前端：Vite + React 19 + Tailwind v4 + shadcn（radix 基座）
- 端口：后端 **8791**（同时托管 `web/dist`），前端 dev **5273**（`/api` 代理到 8791），llama-server **8792**（`gguf_port` 可改）
- 配置：环境变量 > `%APPDATA%\TT_Persona\config.json` > 内置默认（`app/config.py`）；启动脚本只管拉起后端
- 桌面版：Tauri 2 + Rust 1.77+，`decorations: false` 配自绘标题栏；页面来自 `tauri://`，接口走 `http://127.0.0.1:8791`（见 `lib/api.ts` 的 `API_BASE`）；后端输出写 `%APPDATA%\TT_Persona\backend.log`

---

## 4. 硬约束

改动时必须满足：

1. **向量维度 == `model.config.hidden_size`**。不匹配时 `load_vector` 会抛错并指路「人格库 → 重建全部」。
2. **层号与 checkpoint 绑定**。换模型后层号语义全变，人格必须重建、层号必须重扫。
3. **所有前向持 `engine.lock`**。`stream` / `scan` / `inspect_neuron` / `build_trait` 都在锁内，新加的路径照做。
4. **SSE 事件格式固定**：`{"type": "meta"|"delta"|"done"|"error", "payload": ...}`。前端 `lib/api.ts` 按这个解析。
5. **改前端源码后跑 `npm run build`**。8791 读的是 `app/web/dist`，dev server 只服务 5273。
6. **仓库只放代码和小向量**。权重、`venv`、`node_modules` 走 `.gitignore`。

---

## 5. 核心代码路径

改机制从这几个函数下手：

```python
# 加载与结构探测
Engine._load()          # 读 config（model_dir/model_id/dtype/device），带显存预检与错误翻译
Engine._resolve_model() # 显式配置的路径不存在 → 人话报错（绝不静默联网下载）
Engine._find_layers()   # 兼容 model.layers / model.language_model.layers / ...
_has_ffn(layer)         # 认 mlp / moe / feed_forward 三种命名
dense_mlp(layer)        # 取 dense MLP；MoE 层返回 None
Engine.supports_neuron()# 能力探测，返回 (bool, 人话原因)

# 注入
Engine.install(injection)   # 分发到 trait/multi/neuron，先做层号与神经元编号校验
# mode="multi"：多个人格各注入自己的采集层，权重先归一（除以权重和）再乘 α

# 剂量与向量
Engine.residual_norm(L)     # 该层残差流中位范数，α 的分母（建人格时会存进 .pt 的 norm 字段）
Engine.build_trait(pairs, layer)  # 对比均值差 → 单位向量

# 扫描与生成
Engine.scan(pairs, layers)  # 相关性：一次前向抓所有层，算激活差
Engine.scan_causal(layer, prompt, sample)  # 因果：批量 16 神经元/前向，KL 排序
Engine.probe_layers(...)    # 试层：progress + cancel（engine.progress / engine.cancel）
Engine.stream(messages, injection, ..., cancel)  # StoppingCriteria 取消 + 10s 超时兜底
Engine._busy(name)          # 持锁上下文，登记 task 名给 UI 的「占线中」
```

两个公式：

```
神经元级:  residual += Δ · down_proj.weight[:, j]     Δ = dose · ‖r‖ / ‖col_j‖
方向级:    residual += α · ‖r‖ · v
```

`‖r‖` 是该层残差流中位范数，所以 α 与 dose 都是**相对量**，跨层可比——也是 GGUF 剂量映射的基础（转换器把 `‖r‖·v` 烘进 cvec 文件，llama 侧 strength == α）。

---

## 6. 常见任务配方

### 6.1 换模型

改配置（三选一，优先级：环境变量 > config.json > 内置默认）：

```bash
# 环境变量方式
set TT_MODEL_DIR=D:/AI/LLM/models/目标模型
set TT_MODEL_ID=org/目标模型
```

或直接改 `%APPDATA%\TT_Persona\config.json` 的 `model_dir`（界面右上角 ⚙ 也行），然后点「重试加载」（`POST /api/engine/reload`）。注意：**显式配置的路径不存在会直接报人话错误，不会静默联网下载**；想在线加载就把 `model_dir` 清空。

启动后去「人格库 → 重建全部」（或 `POST /api/personas/rebuild`），用各自的提示词 JSON 为当前模型重算向量。**提示词通用，向量跟模型绑定。**

### 6.2 加一个人格

**先试层，再落库。** 别跳过试层——同一根向量注入不同层，出来的是两个人。

写一对提示词（`traits/<name>.json` 或直接传）：

```json
{"target": ["用X的语气回答：问题一", "..."], "neutral": ["用平常的语气回答：问题一", "..."]}
```

规则：**两边问的事情一致，差别只在语气**；条数相等；少样本写法必须停在 `答：` 上（向量在最后一个 token 采，停在问号会采错位置）。

```bash
# 1) 四层各建一次向量、各生成一句
curl -X POST http://127.0.0.1:8791/api/probe-layers -H "Content-Type: application/json" -d '{
  "target":[...], "neutral":[...], "layers":[8,12,16,20,24,28], "alpha":0.6}'

# 2) 选定层后落库
curl -X POST http://127.0.0.1:8791/api/personas -H "Content-Type: application/json" -d '{
  "name":"sarcastic","label":"阴阳怪气","layer":18,"alpha":0.6,
  "color":"#7F77DD","notes":"","target":[...],"neutral":[...]}'
```

层号靠试：攻击类 L18、亲密类 L22、L26 基本推不动。**示范越多向量越强，α 要相应调低**（6 条用 0.6~0.7，8 条用 0.55）。

神经元型人格不建向量，直接存配方：

```bash
curl -X POST http://127.0.0.1:8791/api/personas -H "Content-Type: application/json" -d '{
  "name":"villain2","label":"反派二号","kind":"neuron","color":"#E24B4A","notes":"",
  "specs":[{"layer":14,"neuron":8949,"dose":1.0},{"layer":13,"neuron":7956,"dose":-1.0}]}'
```

### 6.3 让 MoE 模型支持神经元模式（进阶）

当前 `dense_mlp()` 对 MoE 返回 `None`，界面上会灰掉神经元模式。要支持，需要：

1. 给神经元编号加一个专家维度：`neuron = expert_id * expert_inter + j`
2. `hook_neuron` 里改成 hook 到 `mlp.experts[expert_id].down_proj`
3. 注意每个 token 只路由到 top-k 个专家（Qwen3.6-35B-A3B 是 8/256），注入只对路由到该专家的 token 生效，效果会被稀释
4. `scan` 的输出维度也要按 `num_experts * expert_inter` 展开

这条路可行但收益有限——MoE 上方向级本来就够用。

### 6.4 加一个 API 端点

`app/server.py` 里加函数 → `app/web/src/lib/api.ts` 里加方法 → `app/verify.py` 里加一项检查。

### 6.5 打包桌面版

```bash
cd app/desktop && npm install && npx tauri build
# 产物：src-tauri/target/release/bundle/nsis/TT_Persona_<ver>_x64-setup.exe
```

改完前端要先 `cd app/web && npm run build`，Tauri 的 `frontendDist` 指向 `web/dist`。

后端路径由 `%APPDATA%\TT_Persona\backend.json` 决定，首次运行自动生成。窗口用 `decorations: false`，标题栏是 `TitleBar.tsx` 画的，窗口控制依赖 `capabilities/default.json` 里那几个 `core:window:allow-*` 权限。

### 6.6 改前端视图

视图组件在 `components/`，共享状态走 `App.tsx` 的 `Ctx`。加视图要同时改三处：`NAV` 常量、`View` 类型、`App` 里的条件渲染。

定位页的两个模式由 `Ctx.locateMode`（`"trait" | "neuron"`）控制，`setLocateMode` 可以从任何页面切换过去——人格库的「新建人格」就是这么跳到定位页的。

### 6.7 GGUF 后端

架构是**旁路**：`gguf_path` 配置了非空路径 → server 不加载 bf16 引擎，`/api/chat` 转发给托管的 llama-server。llama.cpp 只能消费方向向量（造向量/试层/扫描全部 409 人话拒绝），向量经 `app/cvec_convert.py` 转成 control vector GGUF。

```bash
# 1) HF 后端下把人格建好（.pt 里存了 norm）
# 2) 转换（也可在人格库点「转 GGUF」）
curl -X POST http://127.0.0.1:8791/api/personas/evil/convert \
  -H "Content-Type: application/json" -d '{"gguf_path":"D:/AI/LLM/models/x-Q4_K_M.gguf"}'
# 3) 设置 gguf_path + llama_server_bin → 重启后端 → 直接对话
```

关键机制（改这块前先懂）：

- **剂量映射**：cvec 文件里写 `单位向量 × ‖r‖(L)`，llama 侧 `strength == α`。文件张量 `direction.{L}` 用 **0-based** 层号（b9284 的 `tensors[il] ← 槽 il-1`，所以 direction.{L} 落在 block L 输出，与 HF forward_hook 逐块对齐；`direction.{L+1}` 是旧格式 v1，会偏一层，文件带 tt_persona.format=1 会被拒绝并引导重转）。
- **懒重启**：llama.cpp 的控制向量只能启动时设置。注入参数（人格/α/组合）的签名变了，下次对话前自动重启 llama-server（5~30s）。
- **进程管理**：PID 文件 + 进程名核验清理孤儿（父进程被硬杀时 atexit 不跑，孤儿占着端口会让新进程白跑——Windows 允许多重绑定同一端口）；`--control-vector-scaled` 的 `FNAME:SCALE` 按冒号切分且必须恰好两段，所以 spawn 时 cwd 设为 traits 目录、传相对文件名。
- **思考模式**：Qwen3.5 默认输出 `reasoning_content`，桥接层传 `chat_template_kwargs.enable_thinking=false` 关掉（b9284 支持），并兜底跳过 reasoning 增量。

### 6.8 新接口清单（2026-11 施工新增）

`GET/PATCH /api/config`（统一配置）、`POST /api/engine/reload`（error 态自救/换模型）、
`GET /api/engine/log`（桌面版后端日志）、`POST /api/scan-cancel`（停试层/因果/重建）、
`POST /api/personas/{name}/convert`（转 GGUF cvec）、`POST /api/observe`（激活·人格向量投影）、
`POST /api/sweep`（剂量阶梯）、`POST /api/eval/truthful`（诚实评测）。加端点照旧三处同步：server.py → api.ts → verify.py。

---

## 7. 验证

```bash
D:/AI/LLM/venv/Scripts/python.exe app/verify.py        # 九项，全部 PASS 退出码 0
D:/AI/LLM/venv/Scripts/python.exe app/verify.py --pre  # 环境预检，不需要后端在跑
```

十一项：模型就绪 / 人格库可读 / 流式生成 / 多层注入 / 神经元扫描 / 神经元注入 / 人格重建（临时人格）/ 导出导入闭环 / 错误路径（越界与重名必须 4xx+中文）/ 诚实评测（truthful 方向 d′>0.5）/ GGUF 后端（配置了才跑）。层号取自 `/api/status`，不写死，小模型也能跑。MoE 下神经元两项显示「跳过」。施工 PR 合并前必须全绿。

---

## 8. 已知坑（都踩过）

| 现象 | 原因 | 处理 |
|---|---|---|
| `Torchvision 缺失` | `AutoProcessor` 依赖它 | `pip install torchvision`（同 CUDA 索引） |
| Windows 脚本输出乱码 | 控制台 GBK | `subprocess(..., encoding='gbk', errors='ignore')` |
| 访问 127.0.0.1 报 502 | 环境有 `http_proxy` | 脚本里 `build_opener(ProxyHandler({}))`（verify.py 已处理） |
| shadcn 把文件写到 `@/` 目录 | TS6 移除了 `baseUrl`，CLI 解析不到别名 | 手工搬回 `src/components/ui/` |
| 无头截图看不到变化 | Chrome 缓存 | URL 加 `?cb=$RANDOM` |
| 输出里出现 `<think>` | 剂量偏大时模型重发思考标记 | 前端 `clean()` 过滤 |
| 前端改了页面照旧 | 忘了 `npm run build` | 构建，或浏览器加 `?v=2` |
| 取消后 generate 崩 `Tensors must have same number of dimensions` | 自定义 StoppingCriteria 返回了 `(batch,1)`，生成循环拿它跟 1D 的 `unfinished_sequences` 按位与，广播成 2D | 返回 `(batch,)` 形状（抄 `EosTokenCriteria` 的 `.any(dim=-1)`） |
| 客户端断流后锁被占几分钟 | sync 生成器卡在 streamer 的 `get()` 里，GeneratorExit 注入不进去 | worker 线程 + `cancel` Event + `StoppingCriteria`，断连即叫停（见 `server.py /api/chat`） |
| GGUF cvec 报 `invalid (non-F32) direction tensor` | 张量类型写成了 GGUF 元数据枚举的 F32=6（那是 Q5_0） | 张量类型用 ggml_type 枚举：`GGML_TYPE_F32 = 0` |
| llama-server 起来了但注入没效果 | 端口上挂着孤儿 llama-server（父进程被硬杀，atexit 没跑），新进程的请求被老进程接管 | `_kill_stale()` 按 PID 文件 + 进程名清理；测试后别用 `taskkill /F` 杀 server.py，正常 Ctrl+C 让 atexit 收尾 |
| `--control-vector-scaled` 报格式错 | `FNAME:SCALE` 按冒号切分必须恰好两段，Windows 盘符路径 `D:/...` 有三个冒号段 | spawn 时 cwd 设为 traits 目录，传相对文件名 `name.cvec.gguf:0.6` |
| GGUF 对话全空、无报错 | Qwen3.5 默认思考模式，内容在 `delta.reasoning_content` 里 | 请求带 `chat_template_kwargs.enable_thinking=false`（b9284 支持） |
| 换了人格/α 后 GGUF 输出没变 | llama.cpp 控制向量只在启动时生效 | 懒重启机制：签名变了下次对话自动重启 llama-server |
| 模型路径写错后开始悄悄下载 8GB | 旧逻辑目录不存在就回落 HF repo id | 已修：显式配置的路径不存在 → 人话报错；仅 `model_dir` 为空才在线加载 |
| 清理资源的代码写了等于没写 | `handles, desc = self._install(...)`——异常时 `handles` 还是旧值，已注册的 hook 一个也摘不掉（GC 不注销 hook，它活在 `module._forward_hooks` 里），泄漏注入持续到 reload | 容器由调用方创建、callee 往里追加：`handles = []` → `self._install(inj, handles)` → except 里遍历同一个列表 |
| 改注入层号后 GGUF 输出没变 | llama.cpp 的控制向量只在启动时设置 | 懒重启机制：签名变了下次对话自动重启 llama-server |

---

## 9. 边界

- **MoE 模型走方向模式。** 专家层里没有统一的 `down_proj`。
- **GGUF 是方向级旁路后端。** 方向注入经 cvec 转换器 + 托管 llama-server 实现（实测 Q4_K_M 110–131 tok/s）；造向量、试层、神经元扫描、神经元注入在 GGUF 下物理不可行（llama.cpp 无逐层 API），界面灰掉 + API 返回人话 409，不要硬造。
- **剂量窗口窄。** ±0.3 几乎原样，±0.8 效果明显，±1.5 以上崩坏（GGUF 上同样成立：α=3 实测崩坏）。
- **换风格，换不了能力。** 它调动模型训练时已具备的表达能力；能力上限由模型本身决定。
- **不做 torch.compile / bitsandbytes / Windows 线性注意力内核。** Windows+新卡编译链风险大；`causal_conv1d`、`flash-linear-attention` 未装时 transformers 回退参考实现，属可接受损失，装得上再说。
- **不引入云端依赖。** HF 在线下载仅限 `model_dir` 为空且显式配置 repo id 的场景，其余功能 100% 离线。
