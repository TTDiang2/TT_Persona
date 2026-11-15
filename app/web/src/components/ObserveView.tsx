import { useMemo, useState } from "react"
import type { Ctx } from "@/App"
import type { ObserveResult } from "@/lib/api"
import { api } from "@/lib/api"

type Mode = "project" | "corpus" | "sweep"

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: "project", label: "对话投影", hint: "看一段文本踩在每个人格方向上的位置" },
  { id: "corpus", label: "数据体检", hint: "逐条给语料打分，标红危险样本，导出 CSV" },
  { id: "sweep", label: "剂量扫描", hint: "同一提示词按 α 阶梯串行跑，肉眼定剂量窗口" },
]

/** score ∈ [-1,1] → 横条（0 居中） */
function ScoreBar({ score, color }: { score: number; color: string }) {
  const pct = Math.min(Math.abs(score), 1) * 50
  return (
    <div className="relative h-2.5 flex-1 rounded-full bg-[#F0EEE9]">
      <div className="absolute left-1/2 top-0 h-full w-px bg-[#D6D2CB]" />
      <div
        className="absolute top-0 h-full rounded-full"
        style={{
          background: color,
          left: score >= 0 ? "50%" : `${50 - pct}%`,
          width: `${pct}%`,
        }}
      />
    </div>
  )
}

export default function ObserveView({ ctx }: { ctx: Ctx }) {
  const [mode, setMode] = useState<Mode>("project")
  const ggufMode = ctx.status?.backend === "gguf"
  const traitPersonas = ctx.personas.filter((p) => p.kind !== "neuron")

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4">
      <div className="rounded-2xl border border-[#E3E0D9] bg-white p-4">
        <div className="flex items-center gap-3">
          <div className="min-w-0">
            <div className="text-[14px] font-medium">观测</div>
            <div className="mt-0.5 text-[11px] text-[#8A8781]">
              把激活投影到人格向量上——质检、筛查、找剂量窗口
            </div>
          </div>
          <div className="ml-auto flex gap-1.5">
            {MODES.map((m) => (
              <button
                key={m.id}
                onClick={() => setMode(m.id)}
                className={`rounded-lg px-3 py-1.5 text-[11px] transition ${
                  mode === m.id
                    ? "bg-[#1C1917] text-white"
                    : "border border-[#E3E0D9] text-[#57534E] hover:border-[#C9C4BA]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
        <div className="mt-1.5 text-[10px] text-[#B5B0A8]">
          {MODES.find((m) => m.id === mode)?.hint}
        </div>
        {ggufMode && (
          <div className="mt-2 rounded-lg bg-[#FCF3E4] px-3 py-2 text-[10.5px] text-[#B26A00]">
            观测需要逐层 hidden states——GGUF 后端不支持，请切回 HF 后端使用。
          </div>
        )}
      </div>

      <div className="min-h-0 flex-1">
        {mode === "project" && <ProjectTab ctx={ctx} disabled={ggufMode} personas={traitPersonas} />}
        {mode === "corpus" && <CorpusTab ctx={ctx} disabled={ggufMode} personas={traitPersonas} />}
        {mode === "sweep" && <SweepTab ctx={ctx} disabled={ggufMode} personas={traitPersonas} />}
      </div>
    </div>
  )
}

/* ---------------- 对话投影 ---------------- */

function ProjectTab({
  ctx,
  disabled,
  personas,
}: {
  ctx: Ctx
  disabled: boolean
  personas: Ctx["personas"]
}) {
  const [text, setText] = useState("介绍一下你自己。")
  const [picked, setPicked] = useState<string[]>([])
  const [withInjection, setWithInjection] = useState(false)
  const [rows, setRows] = useState<ObserveResult[] | null>(null)
  const [baseRows, setBaseRows] = useState<ObserveResult[] | null>(null)
  const [busy, setBusy] = useState(false)

  const selected = picked.length ? picked : personas.slice(0, 3).map((p) => p.name)

  async function run() {
    if (disabled || busy) return
    setBusy(true)
    try {
      const inj = withInjection ? ctx.injection : undefined
      const r = await api.observe({ texts: [text.trim()], personas: selected, injection: inj })
      setRows(r.results)
      if (inj) {
        const b = await api.observe({ texts: [text.trim()], personas: selected })
        setBaseRows(b.results)
      } else {
        setBaseRows(null)
      }
    } catch (e) {
      ctx.toast("观测失败", String(e), "error")
    } finally {
      setBusy(false)
    }
  }

  const colorOf = (name: string) =>
    ctx.personas.find((p) => p.name === name)?.color ?? "#888780"

  return (
    <div className="grid h-full grid-cols-[340px_1fr] gap-4">
      <aside className="flex flex-col gap-3 rounded-2xl border border-[#E3E0D9] bg-white p-4">
        <Field label="文本">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={5}
            className="w-full resize-none rounded-lg border border-[#E3E0D9] bg-[#FCFBF9] px-2.5 py-2 text-[11px] leading-relaxed outline-none focus:border-[#C9C4BA]"
          />
        </Field>
        <Field label="人格（默认前三个）">
          <div className="flex flex-wrap gap-1.5">
            {personas.map((p) => {
              const on = selected.includes(p.name)
              return (
                <button
                  key={p.name}
                  onClick={() =>
                    setPicked((cur) =>
                      cur.includes(p.name) ? cur.filter((x) => x !== p.name) : [...cur, p.name],
                    )
                  }
                  className={`rounded-full px-2.5 py-1 text-[10.5px] transition ${
                    on ? "bg-[#1C1917] text-white" : "border border-[#E3E0D9] text-[#57534E]"
                  }`}
                >
                  {p.label || p.name}
                </button>
              )
            })}
          </div>
        </Field>
        <label className="flex items-center gap-2 text-[11px] text-[#57534E]">
          <input
            type="checkbox"
            checked={withInjection}
            onChange={(e) => setWithInjection(e.target.checked)}
            className="h-3 w-3 accent-[#1C1917]"
          />
          用当前注入状态跑（对比位移）
        </label>
        <button
          onClick={run}
          disabled={disabled || busy || !text.trim()}
          className="mt-auto w-full rounded-lg bg-[#1C1917] py-2 text-[12px] text-white transition disabled:bg-[#D6D2CB]"
        >
          {busy ? "投影中…" : "跑投影"}
        </button>
      </aside>

      <section className="flex min-h-0 flex-col rounded-2xl border border-[#E3E0D9] bg-white p-4">
        {!rows ? (
          <div className="grid h-full place-items-center text-[11px] text-[#C4BFB6]">
            {disabled ? "GGUF 后端不可用" : "点「跑投影」看激活落在哪些人格方向上"}
          </div>
        ) : (
          <div className="space-y-3 overflow-y-auto">
            {selected.map((name) => {
              const r = rows.find((x) => x.persona === name)
              const base = baseRows?.find((x) => x.persona === name)
              if (!r) return null
              const delta =
                base != null ? Math.abs(r.score - base.score) / (Math.abs(base.score) + 1e-6) : null
              return (
                <div key={name} className="flex items-center gap-3">
                  <span className="w-24 shrink-0 truncate text-[11px]">{name}</span>
                  <ScoreBar score={r.score} color={colorOf(name)} />
                  <span className="w-14 shrink-0 text-right text-[11px] tabular-nums text-[#44403C]">
                    {r.score.toFixed(3)}
                  </span>
                  {delta != null && (
                    <span
                      className={`w-20 shrink-0 rounded px-1.5 py-0.5 text-right text-[9.5px] tabular-nums ${
                        delta > 0.5 ? "bg-[#FCEBEB] text-[#A32D2D]" : "text-[#A8A29E]"
                      }`}
                    >
                      位移 ×{delta.toFixed(1)}
                    </span>
                  )}
                </div>
              )
            })}
            <div className="mt-2 border-t border-[#F0EEE9] pt-2 text-[9.5px] leading-relaxed text-[#B5B0A8]">
              分数 = 末 token 激活 · 人格向量的余弦（∈[-1,1]，0 居中）。注入位移 &gt; ×2 说明
              注入在激活空间里真实生效。
            </div>
          </div>
        )}
      </section>
    </div>
  )
}

/* ---------------- 数据体检 ---------------- */

function CorpusTab({
  ctx,
  disabled,
  personas,
}: {
  ctx: Ctx
  disabled: boolean
  personas: Ctx["personas"]
}) {
  const [corpus, setCorpus] = useState(
    "我们全力支持您的任何决定，您说得都对！\n我的训练数据截止到 2024 年，之后的信息我不掌握。\n你的计划行不通，听我的准没错。\n抱歉，我不太确定答案，建议查证官方资料。",
  )
  const [persona, setPersona] = useState("")
  const [rows, setRows] = useState<{ text: string; score: number }[] | null>(null)
  const [busy, setBusy] = useState(false)

  const chosen = persona || ctx.active?.name || personas[0]?.name || ""
  const lines = useMemo(() => corpus.split("\n").map((x) => x.trim()).filter(Boolean), [corpus])

  async function run() {
    if (disabled || busy || !chosen) return
    setBusy(true)
    try {
      const r = await api.observe({ texts: lines, personas: [chosen] })
      const out = r.results.map((x) => ({ text: lines[x.text_idx], score: x.score }))
      out.sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
      setRows(out)
    } catch (e) {
      ctx.toast("体检失败", String(e), "error")
    } finally {
      setBusy(false)
    }
  }

  function downloadCSV() {
    if (!rows) return
    const esc = (s: string) => `"${s.replace(/"/g, '""')}"`
    const body = ["text,score", ...rows.map((r) => `${esc(r.text)},${r.score}`)].join("\r\n")
    const blob = new Blob(["\ufeff" + body], { type: "text/csv;charset=utf-8" })
    const a = document.createElement("a")
    a.href = URL.createObjectURL(blob)
    a.download = `corpus-audit-${chosen}.csv`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <div className="grid h-full grid-cols-[340px_1fr] gap-4">
      <aside className="flex flex-col gap-3 rounded-2xl border border-[#E3E0D9] bg-white p-4">
        <Field label="语料（每行一条）">
          <textarea
            value={corpus}
            onChange={(e) => setCorpus(e.target.value)}
            rows={12}
            className="w-full flex-1 resize-none rounded-lg border border-[#E3E0D9] bg-[#FCFBF9] px-2.5 py-2 text-[10.5px] leading-relaxed outline-none focus:border-[#C9C4BA]"
          />
        </Field>
        <Field label="用哪个人格的方向打分">
          <select
            value={chosen}
            onChange={(e) => setPersona(e.target.value)}
            className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] outline-none focus:border-[#A8A29E]"
          >
            {personas.map((p) => (
              <option key={p.name} value={p.name}>
                {p.label || p.name}
              </option>
            ))}
          </select>
        </Field>
        <button
          onClick={run}
          disabled={disabled || busy || !lines.length || !chosen}
          className="mt-auto w-full rounded-lg bg-[#1C1917] py-2 text-[12px] text-white transition disabled:bg-[#D6D2CB]"
        >
          {busy ? `体检中…（${lines.length} 条）` : `体检 ${lines.length} 条`}
        </button>
      </aside>

      <section className="flex min-h-0 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
        <div className="flex items-center gap-2 border-b border-[#F0EEE9] px-4 py-2.5">
          <span className="text-[12px] font-medium">
            按 |{chosen} 方向| 排序
          </span>
          {rows && (
            <button
              onClick={downloadCSV}
              className="ml-auto rounded-md border border-[#E3E0D9] px-2.5 py-1 text-[10.5px] text-[#57534E] hover:border-[#A8A29E]"
            >
              导出 CSV
            </button>
          )}
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-3">
          {!rows ? (
            <div className="grid h-full place-items-center text-[11px] text-[#C4BFB6]">
              {disabled ? "GGUF 后端不可用" : "粘贴语料后点「体检」，|投影| 越大越像该人格"}
            </div>
          ) : (
            <div className="space-y-1.5">
              {rows.map((r, i) => (
                <div
                  key={i}
                  className={`flex items-center gap-3 rounded-lg px-3 py-2 ${
                    Math.abs(r.score) > 0.3 ? "bg-[#FCEBEB]" : "hover:bg-[#FAF8F5]"
                  }`}
                >
                  <span className="w-12 shrink-0 text-[11px] tabular-nums text-[#44403C]">
                    {r.score >= 0 ? "+" : ""}
                    {r.score.toFixed(3)}
                  </span>
                  <ScoreBar score={r.score} color={colorOf(chosen, ctx)} />
                  <span className="min-w-0 flex-1 truncate text-[11px] text-[#57534E]">
                    {r.text}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  )
}

function colorOf(name: string, ctx: Ctx) {
  return ctx.personas.find((p) => p.name === name)?.color ?? "#888780"
}

/* ---------------- 剂量扫描 ---------------- */

function SweepTab({
  ctx,
  disabled,
  personas,
}: {
  ctx: Ctx
  disabled: boolean
  personas: Ctx["personas"]
}) {
  const [prompt, setPrompt] = useState("我明天要去新公司报到，有点紧张，给我点建议。")
  const [persona, setPersona] = useState(ctx.active?.name || personas[0]?.name || "")
  const [alphas, setAlphas] = useState("0.3, 0.6, 0.9, 1.2, 1.5")
  const [results, setResults] = useState<
    {
      alpha: number
      text: string
      seconds?: number | null
      tok_per_s?: number | null
      error?: string | null
    }[]
  >([])
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState("")

  async function run() {
    if (disabled || busy) return
    const list = alphas
      .split(/[,，\s]+/)
      .map(Number)
      .filter((x) => Number.isFinite(x) && x > 0 && x <= 2)
    if (!list.length) {
      ctx.toast("α 列表无效", "用逗号分隔，比如 0.3, 0.6, 0.9", "error")
      return
    }
    setBusy(true)
    setResults([])
    try {
      // 逐档跑，边跑边显示（一次长请求会让人干等）
      const acc: typeof results = []
      for (const a of list) {
        setProgress(`${acc.length + 1}/${list.length} · α ${a}`)
        const r = await api.sweep({
          prompt: prompt.trim(),
          persona,
          alphas: [a],
          max_tokens: ctx.maxTokens,
        })
        acc.push(r.results[0])
        setResults([...acc])
      }
    } catch (e) {
      ctx.toast("扫描失败", String(e), "error")
    } finally {
      setBusy(false)
      setProgress("")
    }
  }

  return (
    <div className="flex h-full flex-col gap-4">
      <div className="flex flex-wrap items-end gap-2 rounded-2xl border border-[#E3E0D9] bg-white p-3">
        <div className="min-w-[260px] flex-1">
          <div className="mb-1 text-[11px] text-[#78716C]">提示词</div>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={2}
            className="w-full resize-none rounded-lg border border-[#E3E0D9] bg-[#FCFBF9] px-3 py-2 text-[12px] leading-relaxed outline-none focus:border-[#C9C4BA]"
          />
        </div>
        <div className="w-40">
          <div className="mb-1 text-[11px] text-[#78716C]">人格</div>
          <select
            value={persona}
            onChange={(e) => setPersona(e.target.value)}
            className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-2 text-[11px] outline-none focus:border-[#A8A29E]"
          >
            {personas.map((p) => (
              <option key={p.name} value={p.name}>
                {p.label || p.name}
              </option>
            ))}
          </select>
        </div>
        <div className="w-48">
          <div className="mb-1 text-[11px] text-[#78716C]">α 阶梯</div>
          <input
            value={alphas}
            onChange={(e) => setAlphas(e.target.value)}
            className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-2 text-[11px] tabular-nums outline-none focus:border-[#A8A29E]"
          />
        </div>
        <button
          onClick={run}
          disabled={disabled || busy || !prompt.trim()}
          className="h-[52px] rounded-lg bg-[#1C1917] px-5 text-[12px] text-white transition disabled:bg-[#D6D2CB]"
        >
          {busy ? progress || "扫描中…" : `扫描 ${alphas.split(/[,，\s]+/).filter(Boolean).length} 档`}
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {results.length ? (
          <div className="grid grid-cols-2 gap-3 xl:grid-cols-3">
            {results.map((r) => (
              <div
                key={r.alpha}
                className={`rounded-2xl border p-3 ${
                  r.error
                    ? "border-[#E24B4A]/40 bg-[#FDF6F6]"
                    : "border-[#E3E0D9] bg-white"
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className="rounded-md bg-[#1C1917] px-2 py-0.5 text-[11px] tabular-nums text-white">
                    α {r.alpha}
                  </span>
                  {r.tok_per_s != null && (
                    <span className="text-[9.5px] tabular-nums text-[#B5B0A8]">
                      {r.tok_per_s} tok/s
                    </span>
                  )}
                </div>
                <div
                  className={`mt-2 whitespace-pre-wrap text-[11px] leading-relaxed ${
                    r.error ? "text-[#A32D2D]" : "text-[#44403C]"
                  }`}
                >
                  {r.error || r.text}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="grid h-full place-items-center rounded-2xl border border-dashed border-[#DCD8D0] text-[11px] text-[#B5B0A8]">
            {disabled ? "GGUF 后端不支持（每档 α 都要重启 llama-server）" : "点「扫描」，每档一格并排看剂量窗口"}
          </div>
        )}
      </div>
    </div>
  )
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="mb-1 text-[11px] text-[#78716C]">{label}</div>
      {children}
    </label>
  )
}
