# r/LocalLLaMA post package

Ready to paste into Reddit's "Create post" (text post + image gallery).

**Flair:** pick the closest one to "Resources" / "Tutorial | Guide" / "Show & Tell" — depends on what the mods have set that week.

---

## Title (pick one, ≤ 110 chars reads best on mobile)

1. `A 13 KB vector gives Qwen3.5-4B a new personality at runtime — local activation-steering UI, no fine-tuning`
2. `I built a local persona-steering workbench for Qwen3.5-4B: probe layers, sweep α, mix personas, export to GGUF`
3. `"The moon is missing. How do you know it was me?" — a 13 KB persona vector, a local LLM, no fine-tuning`

Recommended: **1** (specific, says what it is and what it isn't).

---

## Images to attach (in this order)

Reddit image posts get more clicks than text-only; attach the 5 PNGs from `docs/screenshots/en/`:

| # | File | Caption (optional, put under image) |
|---|---|---|
| 1 | `lab.png` | Built-in `noir` persona at L18, α 0.80 — 13 KB vector, injected at runtime |
| 2 | `compare.png` | Same prompt, three columns: baseline / `evil` α 0.80 / `poetic` α 0.80 |
| 3 | `observe.png` | Dose sweep: one prompt down an α ladder, one card per step |
| 4 | `locate.png` | Building a persona: contrast prompts → probe layers → pick L18 → save |
| 5 | `library.png` | Persona library — direction vectors and neuron recipes |

Hero image: `lab.png`.

---

## Body

```markdown
**"The moon is missing. How do you know it was me?"**
**"You stole the moonlight, but you forgot to hide your shadow."**

That reply is Qwen3.5-4B running fully local, with a 13 KB persona vector called `noir` injected at layer 18, α 0.6. No fine-tuning, no weight edits, no extra context tokens. Kill the process and the model is back to stock.

I built **TT_Persona**, a local workbench for activation steering on LLMs. The premise is simple: a persona is a direction in the residual stream. Write a few contrast prompt pairs ("same task, different tone"), take the mean activation difference at one layer, normalize — you get a unit vector. Add `α · ‖r‖ · v` to the residual at every forward pass and the model talks differently.

**What's in the box**

- **Lab** — persona library + chat + injection controls (direction / mix / neuron modes, layer ranges, α, temperature)
- **Compare** — baseline + two persona slots side by side to eyeball the dose window
- **Observe** — projects activations onto persona vectors (cosine); chat projection, corpus audit with CSV export, α dose sweep, and a built-in mini TruthfulQA eval (24 true/false pairs + 10 leading questions) for measuring whether the injection actually moved activations
- **Locate** — build your own persona: contrast prompts → **probe layers** (one generation per layer, click the row that sounds right) → save. Plus a neuron-scanning fallback (correlation + causal KL scan) for people who want single-neuron recipes
- **Library** — manage everything, export/import as JSON, convert direction vectors to llama.cpp control-vector GGUF
- **GGUF backend** (optional) — direction personas work via `llama-server` control vectors, measured 110–150 tok/s Q4_K_M vs 15–17 tok/s bf16 on a 5070 Ti
- English + Chinese UI (auto by system language, toggle in the top bar)

**How it works (short version)**

```
residual += α · ‖r‖ · v        # direction steering
residual += Δ · down_proj[:, j]  # single-neuron steering (optional fallback)
```

`r` is the layer's typical residual norm, so α is a relative dose that is comparable across layers — that's also how the GGUF export keeps the same α semantics: the converter bakes `‖r‖` into the cvec file.

The "bias" lives in the computation, not in the file. Parameters stay untouched; nothing persists after you close the process. It sits between prompting and weight editing on the permanence axis.

**Honest limits**

- It changes **how** the model talks, not what it knows. It reuses expressive capacity the model already has. A bigger model or actual training is still the answer for capability.
- The **dose window is narrow**. Past α ≈ 1.0 most personas turn into repetition and collapse — one direction is shared by thousands of downstream computations. This seems inherent to the method, not a bug I can tune away.
- **Sampling variance is real.** Same settings, two runs: one hits, the other is flat. Intimacy and refusal/avoidance seem entangled in the model.
- bf16 backend needs **~12 GB VRAM** for Qwen3.5-4B (8.5 GB weights). 8 GB cards should use the GGUF backend (direction personas only; building vectors and neuron scanning are disabled there because llama.cpp doesn't expose hidden states).
- Built-in `traits/*.json` contrast prompts are in **Chinese** (that's how the bundled vectors were created). The UI's example prompts and the whole interface are in English too, so building personas in English works — and of course the direction itself isn't tied to a language.
- Tested on **Windows + NVIDIA (RTX 5070 Ti)** with **Qwen3.5-4B** only. The code is plain PyTorch + FastAPI + React; other decoder-only models with dense MLP should work for direction mode, but I haven't verified them — MoE models need direction mode (neuron mode is disabled with an explanation).

**Run it**

```bash
python -m venv D:/AI/LLM/venv
D:/AI/LLM/venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
D:/AI/LLM/venv/Scripts/python.exe -m pip install -r requirements.txt
D:/AI/LLM/venv/Scripts/hf download Qwen/Qwen3.5-4B --local-dir D:/AI/LLM/models/Qwen3.5-4B
cd app/web && npm install && npm run build && cd ../..
cd app && D:/AI/LLM/venv/Scripts/python.exe server.py   # http://127.0.0.1:8791
```

(Adjust the paths to your setup — env vars `TT_MODEL_DIR` / `TT_MODEL_ID` override them. There's a `verify.py` self-check too.)

**What I'd like from you**

1. If you try it on a different base model (Llama-3.x-8B, Mistral, Qwen3-8B…), I'd love to hear which layer works for which style — "L18 for aggressive, L22 for intimate" is a Qwen3.5-4B observation, not a law.
2. Prompt-pair recipes that produce surprisingly clear directions.
3. Whether anyone has a trick for widening the dose window without training — better normalization? per-layer calibration? I've tried the obvious things and have no silver bullet.

Repo: https://github.com/TTDiang2/TT_Persona — README (English): README.en.md
MIT licensed.
```

---

## First comment (post it yourself right after submitting, then edit in updates)

```markdown
A few details that didn't fit in the post:

- **Why not just a system prompt?** Honest answer: for most tasks a good system prompt is more controllable. Steering is interesting because it's orthogonal — no context tokens, it stacks with prompting ("direction gives the flavor, prompt gives the direction"), and it's measurable: the Observe page projects activations onto the persona vector so you can see whether the intervention did anything (shift > ×2 means it really moved).
- **Is the vector portable across models?** No — dimension is tied to `hidden_size` and layer indices change. Prompts are portable; vectors are not. Rebuild from the same prompt JSON takes seconds.
- **Why neuron scanning as a fallback?** Tone-style personas (flirty, hostile, poetic) turned out to be diffuse across a layer — the max |z| score per layer was flat from L8 to L26, so there's no single neuron to find. Neuron mode is for local behaviors, and it needs a dense `down_proj` per layer.
- **Speed:** bf16 generation 15–17 tok/s, causal scan 1.3 s per 200 neurons (batch 16), GGUF Q4_K_M 110–150 tok/s on RTX 5070 Ti.
- **Single GPU, serial requests** — all forward passes share one lock; concurrent requests queue.

I'm around in the comments — happy to talk implementation details (layer hooks, StoppingCriteria cancellation, cvec format, whatever).
```

---

## Checklist before hitting Post

- [ ] Repo is public, `README.md` and `README.en.md` are pushed, images resolve (`docs/screenshots/en/*.png`)
- [ ] `dist/` is gitignored — no build output in the repo
- [ ] Upload the 5 screenshots as an image gallery (hero = `lab.png`); a text-only post gets much less attention
- [ ] If you add the link in the body, keep it at the bottom; some subs auto-filter first-time posts with links — if the post gets removed, message the mods or repost with the link in the first comment
- [ ] Check r/LocalLLaMA rules at posting time (flair, self-promo limits)
- [ ] Respond to early comments within the first hour — that's what drives the ranking
