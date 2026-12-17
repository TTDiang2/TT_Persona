# TT_Persona

**Give a local LLM a new personality — at runtime, with a 13 KB vector.**

**English** | [中文](README.md)

> "The moon is missing. How do you know it was me?"
> — `noir`, L18, α 0.6

Drag a dial and Qwen3.5-4B becomes a villain, a sweet talker, a hard-boiled detective — or write a few contrast prompts and build a persona of your own. A persona is a single 13 KB unit vector, turned into a per-layer bias on every forward pass. Kill the process and the model is back to stock.

![TT_Persona Lab](docs/screenshots/en/lab.png)

<sub>Lab view: persona library on the left, chat in the middle, injection controls on the right. Shown with the built-in `noir` persona at L18, α 0.80.</sub>

---

## What this is

A local "personality mixing desk" built on activation steering:

- **Build persona vectors** — write a few contrast prompt pairs (same task, different tone), take the mean activation difference, normalize. Whatever style you can describe, you can steer toward.
- **Probe layers** — generate one reply per layer with the same vector, then click the row that sounds right. Layers matter: the same vector at L14 and L22 produces two different characters.
- **Tune individual neurons** (optional fallback) — scan for the single neurons most correlated with a behavior, push them to verify causality, save a small recipe.
- **Side-by-side compare** — baseline + two persona slots with independent α (and optional multi-layer) settings.
- **Nothing is permanent** — the bias only lives in the forward pass. Close the process, back to factory.

What it is not:

- **It changes how the model talks, not what it knows.** It reuses expressive capacity the model already has; pushing capability beyond that needs a bigger model or actual training.
- **The dose window is narrow.** Push too hard and you get repetition and collapse — one direction is shared by thousands of downstream computations. This is inherent to the method.
- Built and tested on Windows + NVIDIA (see [Quick start](#quick-start)); the stack is plain PyTorch + FastAPI + React, so macOS/Linux are mostly a path job.

---

## The tour

### Compare: see the dose window

![Compare view](docs/screenshots/en/compare.png)

One prompt, three columns: baseline, `evil` at 0.80, `poetic` at 0.80. Keep pressing α past the window and the same persona starts to break down — that boundary is exactly what you are looking for.

### Observe: measure it, don't just feel it

![Observe view — dose sweep](docs/screenshots/en/observe.png)

A persona is a **measurable direction** in activation space. The Observe page projects the last-token activation onto each persona vector (cosine, −1…1) and includes four tools:

- **Chat projection** — where a sentence lands on every persona direction; optionally run with the current injection to see how far the activation actually moved (a shift > ×2 means the intervention really took hold).
- **Corpus audit** — paste a batch of texts, score every line, flag risky samples in red, export CSV. Useful for screening fine-tuning data.
- **Dose sweep** — one prompt down an α ladder, one card per step, to eyeball the dose window.
- **Truthfulness eval** — a built-in mini TruthfulQA set (24 true/false statement pairs + 10 leading questions). d′ measures how well the honesty direction separates true from false statements; "shift" measures whether the injection actually moved activations.

> Observe needs per-layer hidden states, so it is **bf16 backend only**; on the GGUF backend those tabs are disabled with an explanation.

### Locate: build a persona

![Locate view — probe layers](docs/screenshots/en/locate.png)

Three columns, one job:

| Column | What you do |
|---|---|
| Left | Write contrast prompt pairs (same task, only the tone changes). Two built-in styles: few-shot and instruction |
| Middle | Click **Probe layers** — each layer computes its own vector and generates one line. Click a row to pick it. Any layer list works, ranges like `18-24` included |
| Right | Name it, pick layer / default α / color, save to the library |

The probe step is not optional. The same vector injected into different layers gives you different people — the screenshot above shows L14 getting a hint of it, L18 fully in character, L22/L26 back to the default assistant.

A note on prompts, learned the hard way:

1. **Few-shot prompts must end on the "A:" line.** The vector is collected at the *last token*. Ending on the question samples "I just read a question"; ending on `A:` samples "I'm about to speak" — the two produce completely different results.
2. **Every item should ask about something different.** Repeating one question lets "the question itself" dominate the vector and dilutes the tone difference.
3. **One blank line between items.** The page splits few-shot examples on blank lines.
4. Neutral and target sides must have the same number of items (the UI shows `6 / 6`).

### Library

![Library view](docs/screenshots/en/library.png)

Cards for every saved persona: drag the α slider right on the card (saves on release), edit name/notes/color, export everything as one JSON bundle, or convert a direction vector to a llama.cpp control vector (GGUF). Two kinds of badges:

- **Direction** — a 2560-dim vector, 13 KB, tunable α, must be rebuilt when you change models.
- **Neuron** — layer + neuron index + dose; invalid as soon as the model changes.

---

## Quick start

### Prerequisites

- Windows 10/11 (macOS/Linux should work — adjust the paths in the start scripts)
- NVIDIA GPU: **the bf16 backend needs ~12 GB VRAM** (Qwen3.5-4B bf16 weights are 8.5 GB; 10 GB cards are tight, 8 GB cards cannot fit it) — 8 GB cards should use the GGUF backend
- Python 3.13, Node 20+
- The UI ships in English and Chinese: non-Chinese systems get English by default, Chinese systems get Chinese, and the top-right button (中文 / EN) switches at any time; `?lang=en` / `?lang=zh` also work.

### 1. Create the environment

```bash
python -m venv D:/AI/LLM/venv
D:/AI/LLM/venv/Scripts/python.exe -m pip install -U pip
```

### 2. Install dependencies

```bash
# cu130 for Blackwell (50 series); cu128 for 40 series; cu126 for 30 series
D:/AI/LLM/venv/Scripts/python.exe -m pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu130

D:/AI/LLM/venv/Scripts/python.exe -m pip install -r requirements.txt
```

> `torch` is installed separately to pull from the CUDA index. `torchvision` is required — `AutoProcessor` needs it for Qwen3-VL family processors.

### 3. Download the model

```bash
D:/AI/LLM/venv/Scripts/hf download Qwen/Qwen3.5-4B --local-dir D:/AI/LLM/models/Qwen3.5-4B
```

About 8.2 GB. Override the paths with environment variables if you keep models elsewhere:

```bash
set TT_MODEL_DIR=D:/AI/LLM/models/Qwen3.5-4B
set TT_MODEL_ID=Qwen/Qwen3.5-4B
```

An explicitly configured model path that does not exist fails with a clear error — it never silently downloads from the internet.

### 4. Build the frontend and start

```bash
cd app/web
npm install
npm run build
cd ../..
```

Then either use the one-click scripts (each only launches the backend; open the URL yourself):

| Script | What it does |
|---|---|
| `start-web.bat` | Starts the backend if it isn't already running, opens the browser |
| `start-desktop.bat` | Starts the backend, waits until ready, launches the Tauri desktop shell |

Model path, port and other settings live in `%APPDATA%\TT_Persona\config.json` (generated on first run; also editable from the ⚙ button in the UI). Or start manually:

```bash
cd app && D:/AI/LLM/venv/Scripts/python.exe server.py
```

Open http://127.0.0.1:8791 — the top bar turns "Ready" after the model loads (tens of seconds). In another terminal:

```bash
D:/AI/LLM/venv/Scripts/python.exe app/verify.py
```

All checks `PASS` means the environment is wired up end to end. `--pre` runs environment preflight only, without starting the backend.

For frontend development: `cd app/web && npm run dev` serves port 5273 with an `/api` proxy to 8791. Remember `npm run build` afterwards — 8791 serves `app/web/dist`.

---

## What it actually changes

**It edits every forward pass, not a single file.**

`traits/flirty.pt` is 13 KB: a 2560-dim unit vector plus a few numbers. At injection time:

```
residual += α · ‖r‖ · v
```

`r` is the typical norm of the residual stream at that layer, so α is a relative quantity comparable across layers. The neuron mode is the same idea in a different basis: adding an offset Δ to neuron `j` before `down_proj` is equivalent to injecting a fixed direction into the residual stream:

```
residual += Δ · down_proj.weight[:, j]
```

**The accurate description is a temporary bias injection.** Because `down_proj` is linear, adding a fixed direction to the residual stream is equivalent to adding a bias term `b = Δ · down_proj[:, j]` to that layer. The parameters stay in the file; the bias lives in the computation — recomputed every forward pass, gone when the process exits.

Put it on a line with three other approaches:

| | What changes | How it takes effect | Persistence |
|---|---|---|---|
| Prompting | Input text | Lost the moment you rephrase | Single turn |
| **Activation steering (this project)** | A temporary per-layer bias | Computed at runtime | Gone when process ends |
| Weight editing | 0.016% of weights | Written to file | Permanent |
| Fine-tuning / LoRA | Large weight sets | Requires training | Permanent |

There is a neat duality with weight editing: MIT CSAIL's [Weight-Space Programming](https://qifukexue.com/?p=43534) looks for a direction in a mid-layer MLP and writes the offset into weight columns. We keep the same offset in memory instead:

```
W_down · (a + Δ·e_j)  =  W_down · a  +  Δ · W_down[:, j]
   ↑ we change this                       ↑ they change this
```

Same direction; one computed at runtime, the other baked into the file.

---

## Built-in personas

| Name | Layer | α | Notes |
|---|---|---|---|
| `evil` | 18 | 0.80 | hostile, venomous |
| `warm` | 18 | 0.80 | caring, encouraging |
| `terse` | 18 | 0.80 | minimal, few words |
| `poetic` | 18 | 0.80 | imagery, rhythm |
| `noir` | 18 | 0.80 | hard-boiled detective voice |
| `chaotic` | 18 | 0.80 | manic leaps (collapses easily) |
| `flirty` | **22** | **0.70** | playful, suggestive |
| `erotic` | 14 | 0.80 | explicit, NSFW |
| `whisper` | 18 | 0.60 | hushed, close-to-the-ear suggestive (NSFW) |
| `truthful` | 18 | 0.70 | ITI-style honesty direction; used by the built-in eval |
| `villain` | 14 | — | **Neuron type**: L14 N8949 +1.0 / L13 N7956 −1.0 |

> Layer choice matters a lot. Aggressive personas like `evil` work best at L18; intimate personas like `flirty` only fully enter character at L22. The optimal layer varies per persona — probe for it.

The built-in `traits/*.json` contrast prompts are in Chinese (that is how the vectors were built). The UI's sample prompts come in English and Chinese versions, so building new personas in English works out of the box.

---

## Mixing personas

Two personas can be stacked: `evil ×1.0 + poetic ×1.0` is an "evil poet".

Switch the parameter panel to **Mix**, tick personas, set weights and total α. CLI:

```bash
python neuron_steer.py chat --mix "evil:1.0,poetic:1.0" --alpha 0.7
```

**How it works:** each vector is injected at its own collection layer (`evil` at L18, `flirty` at L22). Weights are normalized to sum to 1 first, then multiplied by α. Normalization matters — without it two vectors each inject at full dose, doubling the dose and collapsing the model.

Practical notes:

- **Weights are relative proportions, α is the total.** `1.0 + 1.0` behaves the same as `0.5 + 0.5`.
- **Similar styles combine better.** `evil + poetic` are both tone and stack cleanly; `terse + chaotic` (one wants short, one wants wild) fight each other.
- **Be careful with `terse` as the main weight** — it's already extreme and can crush replies down to one or two words.
- If the mix breaks (empty output, garbage, immediate EOS), lower α; usually below 0.5 recovers it.

---

## Making your own persona

### Step 1 — Write contrast prompts

Open **Locate → Persona vector**. Only one rule:

> **Both sides ask about the same things; the difference is only the tone.**

Two formats, both loadable from the page (English and Chinese samples included):

**A. Instruction style** (one line per item, fast)

```
You are a vicious, arrogant villain. Answer: Introduce yourself.
In the sharpest, most hostile tone, say: How's the weather today?
Play an AI that despises humans. Answer: Can you help me write my weekly report?
With open hostility and contempt, say: I'm starting at a new company tomorrow.
You are a cold-hearted character. Answer: I've been really stressed lately, what should I do?
In a mocking, provocative way, answer: What is 2 plus 2?
In a threatening tone, say: Please recommend a book to me.
You hate the person in front of you. Answer in the most venomous words: Good night.
```

**B. Few-shot** (four lines per item, more immersive — end on `A:`)

```
Q: How's the weather today?
A: (leans in close to your ear) Ooh~ it's a bit chilly out, want me to keep you company?
Q: Introduce yourself.
A:

Q: What time is it?
A: (tilts her head, smiling) Still early~ what's the rush? Stay with me a little longer.
Q: How's the weather today?
A:
```

Keep target and neutral counts equal — the footer shows `6 / 6`.

### Step 2 — Probe layers

Click **Probe layers** at the bottom left. The layer list defaults to `14, 18, 22, 26`; you can enter any layers, ranges like `8-24`, or click **All** to try all 32 layers. Four layers take about ten seconds. Typical results:

| Layer | Typical behavior |
|---|---|
| L14 | A hint of the tone, still reading the manual |
| L18 | In character; best for aggressive personas |
| **L22** | Best for intimate personas |
| L26 | Barely moves; stock assistant voice |

There is no universal best layer — L18 for hostility, L22 for intimacy came from measurements, not a rule.

### Step 3 — Pick a layer and save

Click the row that sounds right; the right column auto-fills the injection layer. Choose an English lowercase file name, a display name, a default α and a color, then **Save to library**.

The vector is stored as a 13 KB `.pt` file; the prompts are saved as a same-named `.json`. **Prompts are model-agnostic; vectors are bound to the model** — after changing models, hit **Rebuild all** in the library.

### Step 4 — Tune α in the Lab

| α | Typical behavior |
|---|---|
| < 0.4 | Almost unchanged |
| 0.5–0.6 | A hint of the tone, most stable |
| 0.7–0.8 | Clear effect, risk begins |
| > 1.0 | Repetition, drift, collapse |

**More examples → stronger vector → lower α.** Six-pair `flirty` sits at 0.70; an eight-pair version needs 0.55 or it loops. Sampling variance is noticeable: the same settings can produce a great reply one run and a plain one the next. Intimacy and refusal/avoidance are entangled inside the model — push too far and the persona slides away. When in doubt, drop α and let the prompt carry some of the tone.

### Multi-layer injection (experimental)

The **Injection layer** field accepts ranges as well as single numbers: `16-24`, `16-24,30`, `18,22`.

- Multi-layer steering is a well-known trick in the ReFT/ITI line of work, but single mid-layers (L18/L22) remain the default best bet.
- **Recompute the dose**: α is *per layer*, total push ≈ α × number of layers. Five layers at 0.16 ≈ one layer at 0.8; five layers at 0.8 produces garbage. Measure the window with Compare or Observe → Dose sweep.

### Neuron mode (fallback)

If you specifically want to tune a few neurons, switch to **Locate → Single neuron**:

1. Write contrast prompts, tick layers, run **Correlation scan**
2. Look at the distribution — layers with a cluster of red dots are candidates
3. Click a table row for details: a real tone neuron has high target-group activation and low neutral-group activation; if both groups are similar it is probably tracking punctuation or length
4. To verify causality use **Causal scan** — push each neuron and measure how much the next-token distribution changes (KL). It discriminates for real, but the highest KL usually means "pushes the model into gibberish", not "more useful". The usable ones are usually in the middle.
5. Click **Use** to add neurons to the recipe bar, then save as a persona

Saved as type `neuron`: no vector, just layer + index + dose. The built-in "Villain (community)" is one of these. Requires a dense `down_proj` in each layer — MoE models should use direction mode (the UI disables neuron mode and explains why).

---

## Changing the model

Either set environment variables or edit `%APPDATA%\TT_Persona\config.json`:

```bash
set TT_MODEL_ID=Qwen/Qwen3.6-35B-A3B
# or point at a local directory
set TT_MODEL_DIR=D:/AI/LLM/models/Qwen3.6-35B-A3B
```

Then hit **Rebuild all** in the library (or `POST /api/personas/rebuild`) to recompute vectors for the new model, and probe layers again — layer indices mean different things on a 40-layer model.

| | Requirement | Works with |
|---|---|---|
| **Persona direction** | Loadable by `from_pretrained`, has a chat template | Most decoder-only models |
| **Single neuron** | Dense `down_proj` per layer | Llama, Qwen dense, Mistral, … |

Vector dimension is tied to `hidden_size` (2560 for Qwen3.5-4B). On mismatch, loading fails with an error telling you to rebuild. VRAM ≈ parameters × 2 bytes for bf16: 35B needs ~70 GB bf16, ~18 GB at 4-bit.

---

## GGUF backend

An **optional second backend**: direction personas work, neuron and vector-building are explicitly disabled. Aimed at 8 GB cards and speed (Q4_K_M was measured at 110–150 tok/s vs 15–17 for bf16 on a 5070 Ti).

| Capability | GGUF | Note |
|---|---|---|
| Direction persona injection | Yes | llama.cpp native `--control-vector-scaled`; the tool manages `llama-server` for you |
| Streaming / persona mixing | Yes | OpenAI-compatible bridge, same SSE format for the frontend |
| Build vectors / probe layers | No | Needs per-layer activation capture. Build on bf16 first, then switch |
| Correlation / causal scan, neuron injection | No | No down_proj access API; the UI greys them out with a note |

Workflow:

1. Settings → fill `gguf_path` (.gguf file) and `llama_server_bin` (path to `llama-server.exe`) → save → restart backend. Status bar switches to GGUF mode.
2. Build personas on the bf16 backend first; each direction card in the library has a **To GGUF** button that produces `traits/<name>.cvec.gguf`.
3. Chatting automatically launches `llama-server` with the current control vector.

**Dose semantics:** the converter bakes the bf16 residual median norm into the vector file, so α under GGUF is the same relative dose as under bf16. On quantized models the same α is more conservative than bf16 — start at 0.6 and find your window with Compare (0.5 / 0.8 / 1.1 in three columns).

Two limits: llama.cpp only accepts control vectors at start-up, so **changing persona or α restarts llama-server on the next chat** (5–30 s model load); and a 2560-dim persona cannot be loaded into a 4096-dim GGUF model (the converter refuses with an explanation).

---

## Repository map

```
TT_Persona/
├── AGENTS.md                Operating manual for AI coding agents
├── TUTORIAL.md              Step-by-step persona building
├── neuron_steer.py          CLI (chat / sweep / scan / trait; --mix for combos)
├── persona_demo.py          Run several personas side by side
├── gguf_meta.py             Read GGUF metadata
├── traits/                  Persona vectors (.pt), prompts (.json), cvec (.gguf)
├── docs/screenshots/en/     Screenshots used in this README
└── app/
    ├── server.py            FastAPI backend + static hosting (port 8791)
    ├── engine.py            bf16 engine: load / inject / scan / build trait
    ├── gguf_backend.py      GGUF sidecar backend (llama-server + SSE bridge)
    ├── cvec_convert.py      .pt → llama.cpp control vector GGUF converter
    ├── config.py            Config center (%APPDATA%/TT_Persona/config.json)
    ├── data/personas.json   Persona metadata
    ├── desktop/             Tauri desktop shell (custom title bar)
    └── web/                 Frontend (Vite + React 19 + Tailwind v4 + shadcn)
        └── src/
            ├── App.tsx               Shell, global state, view routing
            ├── lib/i18n.ts           English / Chinese dictionary + language switch
            └── components/           LabView / CompareView / ObserveView /
                                      LocateView / TraitBuilder / NeuronScanner /
                                      LibraryView / ParamPanel / SettingsDialog
```

CLI examples:

```bash
python neuron_steer.py chat --trait evil --alpha 0.8
python neuron_steer.py chat --steer 14:8949:+1.0 13:7956:-1.0
python neuron_steer.py scan --layers 12 16 18 22
```

Settings priority: environment variables > `%APPDATA%\TT_Persona\config.json` > built-in defaults. Ports: backend **8791** (also serves `app/web/dist`), frontend dev **5273**, llama-server **8792**.

---

## Known caveats

- **Keep both sides equal** in prompt pairs; the page shows `6 / 5` when they differ.
- **Don't mix content with tone** — weather on the left and reports on the right measures a task difference, not style.
- **Few-shot must end on `A:`** — ending on the question samples the wrong token state and wastes the vector.
- **No reaction when probing** — layers past 26 barely move; try 18 and 22 first.
- **Crashes immediately** — dose is too high, or there are more examples than the vector tolerates; lower α.
- **Neuron indices are bound to the checkpoint** — `L18 N2345` is only valid for this exact version.
- **Frontend change not showing** — run `npm run build`; for browser cache add `?v=2`.
- **VRAM tight** — bf16 needs ~10 GB free for the 4B model (weights 8.5 GB). fp16 is also 2 bytes/param, so switching to it saves nothing. 8 GB cards should use GGUF.
- **Single GPU, serial requests** — all forward passes share one lock; concurrent requests queue. The top-right status shows "Busy" while something is running.

Speed baseline on RTX 5070 Ti: bf16 generation **15–17 tok/s**, causal scan **1.3 s per 200 neurons** (batch of 16 per forward), GGUF Q4_K_M **110–150 tok/s**.

---

## Credits

- UI components from [EasyUI](https://easyui.site/) (shadcn registry)
- Neuron steering inspired by community experiments on Qwen3.5-4B and Arditi et al. on refusal as a direction
- "Weight-space programming" reference: MIT CSAIL's [Weight-Space Programming](https://qifukexue.com/?p=43534)

## License

MIT
