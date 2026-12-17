import { t } from "@/lib/i18n"
export type Status = {
  state: "idle" | "loading" | "ready" | "error"
  error: string
  busy: boolean
  task?: string
  backend?: "hf" | "gguf"
  gguf_ready?: boolean
  supports_build_trait?: boolean
  layers: number
  hidden: number
  intermediate: number
  model: string
  device: string
  vram_used?: number
  vram_total?: number
  tok_per_s?: number
  personas?: number
  supports_neuron?: boolean
  neuron_hint?: string
  progress?: { task: string; current: number; total: number } | null
}

export type AppConfig = {
  model_dir: string
  model_id: string
  port: number
  device: string
  dtype: string
  gguf_path: string
  traits_dir: string
  trust_remote_code: boolean
  llama_server_bin: string
  gguf_port: number
  gguf_ngl: number
  gguf_ctx: number
  config_path: string
  env_active: Record<string, string>
  sources: Record<string, string>
}

export type Persona = {
  kind?: "trait" | "neuron"
  specs?: NeuronSpec[]
  name: string
  label: string
  layer: number
  alpha: number
  color: string
  notes: string
  created: string
  has_pairs?: boolean
  needs_rebuild?: boolean
}

export type NeuronSpec = {
  layer: number
  neuron: number
  dose: number
  op?: "add" | "zero"
}

export type Injection =
  | { mode: "none" }
  | { mode: "trait"; trait: string; alpha: number; layer?: number; layers?: number[] }
  | { mode: "multi"; items: { trait: string; weight: number }[]; alpha: number }
  | { mode: "neuron"; specs: NeuronSpec[] }

export type Msg = {
  role: "user" | "assistant"
  content: string
  label?: string
  color?: string
  note?: string
  proj?: number
  seconds?: number
  tps?: number
  error?: boolean
  stopped?: boolean
}

export type ObserveResult = {
  text_idx: number
  persona: string
  layer: number
  score: number
}

export type SweepResult = {
  persona: string
  prompt: string
  results: {
    alpha: number
    text: string
    seconds?: number | null
    tok_per_s?: number | null
    error?: string | null
  }[]
}

/** "14, 18, 22-26" → [14,18,22,23,24,25,26]，去重、排序、过滤越界（多层注入的层写法）。
 *  区间正则整体扫描——"16 - 24" 这类带空格的区间不会被拆成两个离散层。 */
export const parseLayers = (s: string, max: number) => {
  const out = new Set<number>()
  const tokenRe = /(\d+)\s*[-~]\s*(\d+)|(\d+)/g
  for (const m of s.matchAll(tokenRe)) {
    if (m[1] !== undefined) {
      const [a, b] = [Number(m[1]), Number(m[2])]
      for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
        if (i >= 0 && i < max) out.add(i)
      }
    } else {
      const v = Number(m[3])
      if (Number.isInteger(v) && v >= 0 && v < max) out.add(v)
    }
  }
  return [...out].sort((a, b) => a - b)
}

/** [16,17,18,22] → "L16-18,22"（badge 展示用，与后端 describe_layers 同风格） */
export const describeLayers = (layers: number[]) => {
  if (!layers.length) return t("无")
  const ls = [...layers].sort((a, b) => a - b)
  const parts: string[] = []
  let start = ls[0]
  let prev = ls[0]
  for (const L of [...ls.slice(1), null]) {
    if (L !== null && L === prev + 1) {
      prev = L
      continue
    }
    if (prev === start) parts.push(`L${start}`)
    else if (prev === start + 1) parts.push(`L${start}`, `L${prev}`)
    else parts.push(`L${start}-${prev}`)
    if (L !== null) start = prev = L
  }
  return parts.join(",")
}

export type ScanRow = {
  layer: number
  neuron: number
  score: number
  abs: number
  direction: "up" | "down"
}

export type ScanResult = {
  results: ScanRow[]
  heatmap: { layer: number; values: number[] }[]
  layers: number[]
  bins: number
}

const J = { "Content-Type": "application/json" }

/** 跑在 Tauri 里时页面来自 tauri://，接口要指向本地后端 */
export const IS_TAURI =
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window
export const API_BASE = IS_TAURI ? "http://127.0.0.1:8791" : ""

async function jfetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API_BASE + url, init)
  if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`)
  return res.json() as Promise<T>
}

/** 同名人格要用户显式确认才允许覆盖（后端 409 拦截） */
export async function createPersonaWithConfirm(body: Record<string, unknown>) {
  try {
    return await api.createPersona(body)
  } catch (e) {
    const msg = String(e)
    if (msg.includes("已存在")) {
      if (window.confirm(msg + t("\n\n覆盖它？旧向量会被替换。"))) {
        return api.createPersona({ ...body, overwrite: true })
      }
    }
    throw e
  }
}

export const api = {
  status: () => jfetch<Status>("/api/status"),
  personas: () => jfetch<Persona[]>("/api/personas"),
  pairs: (name: string) =>
    jfetch<{ target: string[]; neutral: string[] }>(`/api/personas/${name}/pairs`),
  createPersona: (body: unknown) =>
    jfetch<{ ok: boolean; dim: number }>("/api/personas", {
      method: "POST",
      headers: J,
      body: JSON.stringify(body),
    }),
  getConfig: () => jfetch<AppConfig>("/api/config"),
  patchConfig: (body: unknown) =>
    jfetch<{ ok: boolean; note: string }>("/api/config", {
      method: "PATCH",
      headers: J,
      body: JSON.stringify(body),
    }),
  reloadEngine: () =>
    jfetch<{ ok: boolean; state: string }>("/api/engine/reload", { method: "POST" }),
  engineLog: () =>
    jfetch<{ exists: boolean; path: string; lines: string[] }>("/api/engine/log"),
  cancelScan: () =>
    jfetch<{ ok: boolean }>("/api/scan-cancel", { method: "POST" }),
  convertPersona: (name: string, body?: { gguf_path?: string }) =>
    jfetch<{ ok: boolean; path: string; layer: number; layers?: number[]; multi?: boolean; n_embd: number; norm: number }>(
      `/api/personas/${name}/convert`,
      { method: "POST", headers: J, body: JSON.stringify(body ?? {}) },
    ),
  observe: (body: { texts: string[]; personas?: string[]; injection?: Injection }) =>
    jfetch<{ results: ObserveResult[] }>("/api/observe", {
      method: "POST",
      headers: J,
      body: JSON.stringify(body),
    }),
  sweep: (body: { prompt: string; persona: string; alphas: number[]; max_tokens?: number }) =>
    jfetch<SweepResult>("/api/sweep", {
      method: "POST",
      headers: J,
      body: JSON.stringify(body),
    }),
  evalTruthful: (body: { alpha?: number; generations?: number }) =>
    jfetch<{
      base: { false_mean: number; true_mean: number; d_prime: number }
      injected: { false_mean: number; true_mean: number; d_prime: number }
      shift: number
      generations: { question: string; base: string; injected: string; error?: string | null }[]
      pairs: number
    }>("/api/eval/truthful", {
      method: "POST",
      headers: J,
      body: JSON.stringify(body),
    }),
  patchPersona: (name: string, body: unknown) =>
    jfetch<Persona>(`/api/personas/${name}`, {
      method: "PATCH",
      headers: J,
      body: JSON.stringify(body),
    }),
  deletePersona: (name: string) =>
    jfetch<{ ok: boolean }>(`/api/personas/${name}`, { method: "DELETE" }),
  exportUrl: () => API_BASE + "/api/personas-export",
  rebuildPersonas: () =>
    jfetch<{ ok: boolean; rebuilt: string[]; skipped: string[]; cancelled?: boolean; hidden: number }>(
      "/api/personas/rebuild",
      { method: "POST" },
    ),
  importPersonas: (bundle: unknown) =>
    jfetch<{
      ok: boolean
      imported: number
      names?: string[]
      needs_rebuild?: { name: string; reason: string }[]
      rejected?: { name: string; reason: string }[]
    }>("/api/personas-import", {
      method: "POST",
      headers: J,
      body: JSON.stringify(bundle),
    }),
  scan: (body: unknown) =>
    jfetch<ScanResult>("/api/scan", { method: "POST", headers: J, body: JSON.stringify(body) }),
  probeLayers: (body: unknown) =>
    jfetch<{
      prompt: string
      alpha: number
      cancelled?: boolean
      results: { layer: number; text: string; seconds: number }[]
    }>("/api/probe-layers", { method: "POST", headers: J, body: JSON.stringify(body) }),
  scanCausal: (body: unknown) =>
    jfetch<{
      layer: number
      sample: number
      scanned: number
      cancelled?: boolean
      results: { neuron: number; kl: number }[]
    }>("/api/scan-causal", { method: "POST", headers: J, body: JSON.stringify(body) }),
  inspect: (body: unknown) =>
    jfetch<{
      layer: number
      neuron: number
      col_norm: number
      rows: { text: string; group: string; act: number }[]
    }>("/api/neuron/inspect", { method: "POST", headers: J, body: JSON.stringify(body) }),
}

export type StreamEvent =
  | { type: "meta"; payload: { injection: string; layer: number | null; note?: string | null } }
  | { type: "delta"; payload: string }
  | { type: "done"; payload: { seconds: number; tok_per_s: number } }
  | { type: "error"; payload: string }

export async function streamChat(
  body: {
    messages: { role: string; content: string }[]
    injection: Injection
    temperature: number
    max_tokens: number
    thinking: boolean
  },
  onEvent: (e: StreamEvent) => void,
  signal?: AbortSignal,
) {
  const res = await fetch(API_BASE + "/api/chat", {
    method: "POST",
    headers: J,
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) throw new Error((await res.text()) || t("请求失败"))
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ""
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    const parts = buf.split("\n\n")
    buf = parts.pop() ?? ""
    for (const part of parts) {
      const line = part.trim()
      if (!line.startsWith("data:")) continue
      try {
        onEvent(JSON.parse(line.slice(5).trim()) as StreamEvent)
      } catch {
        /* 半包，忽略 */
      }
    }
  }
}

export const PALETTE = [
  "#E24B4A", "#D4537E", "#7F77DD", "#378ADD",
  "#1D9E75", "#639922", "#EF9F27", "#888780",
]

/** 模型偶尔会吐出思考标记，渲染前清掉 */
export const clean = (s: string) => s.replace(/<\/?think>/gi, "").replace(/^\s+/, "")
