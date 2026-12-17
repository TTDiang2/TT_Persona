import { useEffect, useRef, useState } from "react"
import {
  AIResponse,
  AIResponseContent,
  AIResponseHeader,
} from "@/components/ui/AIResponse"
import ParamPanel from "@/components/ParamPanel"
import type { Ctx } from "@/App"
import type { Msg } from "@/lib/api"
import { api, clean, describeLayers, parseLayers, streamChat } from "@/lib/api"
import { t } from "@/lib/i18n"

export default function LabView({ ctx }: { ctx: Ctx }) {
  const [input, setInput] = useState("")
  const [busy, setBusy] = useState(false)
  const scroller = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  // 最新 assistant 回复的滚动文本——投影用它，SSE 回调闭包里的 ctx.messages 是
  // 过期快照（复审 P1-4），state 读不到本轮内容
  const lastContentRef = useRef("")

  useEffect(() => {
    const el = scroller.current
    if (el) el.scrollTop = el.scrollHeight
  }, [ctx.messages])

  function markLast(patch: Partial<Msg>, upto?: number) {
    // upto：目标消息的快照序号（发送那一刻的会话长度-1）。
    // 异步回调用它定位，避免慢请求回来时「最后一条」已变成下一轮的新气泡。
    ctx.setMessages((prev) => {
      const next = [...prev]
      const idx = upto != null ? upto : next.length - 1
      const last = next[idx]
      if (last?.role === "assistant") next[idx] = { ...last, ...patch }
      return next
    })
  }

  function stop() {
    abortRef.current?.abort()
  }

  async function send() {
    const text = input.trim()
    if (!text || busy) return
    const history = ctx.messages.filter((m) => !m.error)
    const outgoing: Msg[] = [...history, { role: "user", content: text }]
    setInput("")
    setBusy(true)
    ctx.setMessages([...outgoing, { role: "assistant", content: "" }])
    lastContentRef.current = ""
    const myIdx = outgoing.length   // 本轮 assistant 气泡的序号（会话快照内）
    const ctrl = new AbortController()
    abortRef.current = ctrl

    try {
      await streamChat(
        {
          messages: outgoing.map((m) => ({ role: m.role, content: m.content })),
          injection: ctx.injection,
          temperature: ctx.temperature,
          max_tokens: ctx.maxTokens,
          thinking: false,
        },
        (ev) => {
          if (ev.type === "delta") {
            lastContentRef.current += ev.payload
            ctx.setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              if (last?.role === "assistant")
                next[next.length - 1] = { ...last, content: last.content + ev.payload }
              return next
            })
          } else if (ev.type === "meta") {
            markLast({ label: ev.payload.injection, color: ctx.active?.color, note: ev.payload.note ?? undefined }, myIdx)
          } else if (ev.type === "done") {
            markLast({ seconds: ev.payload.seconds, tps: ev.payload.tok_per_s }, myIdx)
            // 观测（L2）：回复完成后把激活投影到当前人格（HF 后端才有）
            const lastText = lastContentRef.current.trim()
            if (ctx.status?.backend !== "gguf" && ctx.active && lastText) {
              void api
                .observe({ texts: [lastText], personas: [ctx.active.name] })
                .then((r) => {
                  const score = r.results.find((x) => x.persona === ctx.active!.name)?.score
                  if (score != null) markLast({ proj: score }, myIdx)
                })
                .catch(() => {})
            }
          } else if (ev.type === "error") {
            markLast({ content: ev.payload, error: true }, myIdx)
          }
        },
        ctrl.signal,
      )
    } catch (e) {
      if ((e as Error)?.name === "AbortError") {
        markLast({ stopped: true }, myIdx)
      } else {
        ctx.toast(t("生成失败"), String(e), "error")
      }
    } finally {
      abortRef.current = null
      setBusy(false)
    }
  }

  return (
    <div className="flex h-full gap-4">
      <PersonaRail ctx={ctx} />

      <section className="flex min-w-0 flex-1 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
        <div className="flex items-center justify-between border-b border-[#F0EEE9] px-5 py-3">
          <div className="flex items-center gap-2">
            <span className="text-[13px] font-medium">{t("对话")}</span>
            <span className="rounded-full bg-[#F5F3EF] px-2 py-0.5 text-[10px] text-[#78716C]">
              {ctx.mode === "trait"
                ? `${ctx.active?.label ?? "baseline"} · ${describeLayers(parseLayers(ctx.layerSpec, ctx.status?.layers ?? 32)) || `L${ctx.active?.layer ?? "?"}`} · α ${ctx.alpha.toFixed(2)}`
                : ctx.mode === "mix"
                  ? ctx.mixItems.length
                    ? `${t("组合 ×{n}", { n: ctx.mixItems.length })} · α ${ctx.alpha.toFixed(2)}`
                    : "baseline"
                  : ctx.specs.length
                    ? t("{n} 个神经元", { n: ctx.specs.length })
                    : "baseline"}
            </span>
          </div>
          <button
            onClick={() => ctx.setMessages([])}
            className="text-[11px] text-[#A8A29E] transition hover:text-[#A32D2D]"
          >{t("清空会话")}</button>
        </div>

        <div ref={scroller} className="min-h-0 flex-1 space-y-5 overflow-y-auto px-5 py-5">
          {ctx.messages.length === 0 && <Empty />}
          {ctx.messages.map((m, i) => (
            <Bubble key={i} msg={m} color={m.color ?? ctx.active?.color ?? "#888780"} />
          ))}
          {busy && ctx.messages[ctx.messages.length - 1]?.content === "" && (
            <div className="flex items-center gap-2 text-[11px] text-[#A8A29E]">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#1D9E75]" />
              {ctx.messages[ctx.messages.length - 1]?.note || t("生成中")}
            </div>
          )}
        </div>

        <div className="border-t border-[#F0EEE9] p-3">
          <div className="flex items-end gap-2 rounded-xl border border-[#E3E0D9] bg-[#FCFBF9] p-2 focus-within:border-[#C9C4BA]">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
              rows={2}
              placeholder={t("问点什么…（Enter 发送，Shift+Enter 换行）")}
              className="max-h-40 min-h-[44px] flex-1 resize-none bg-transparent px-2 py-1 text-[13px] leading-relaxed outline-none placeholder:text-[#B5B0A8]"
            />
            <button
              onClick={busy ? stop : send}
              disabled={!busy && !input.trim()}
              className={`rounded-lg px-3.5 py-2 text-[12px] text-white transition ${
                busy ? "bg-[#E24B4A] hover:bg-[#C43D3C]" : "bg-[#1C1917] disabled:bg-[#D6D2CB]"
              }`}
            >
              {busy ? t("停止") : t("发送")}
            </button>
          </div>
        </div>
      </section>

      <ParamPanel ctx={ctx} />
    </div>
  )
}

function Bubble({ msg, color }: { msg: Msg; color: string }) {
  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[78%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-[#F2EFE9] px-4 py-2.5 text-[13px] leading-relaxed">
          {msg.content}
        </div>
      </div>
    )
  }
  const streaming = msg.seconds == null && !msg.error && !msg.stopped
  const parts = (msg.label ?? "baseline").split(" · ")
  const timing = [
    msg.seconds != null ? `${msg.seconds}s` : null,
    msg.tps ? `${msg.tps} tok/s` : null,
    msg.proj != null ? `${t("投影")} ${msg.proj.toFixed(2)}` : null,
    msg.stopped ? t("已停止") : null,
  ]
    .filter(Boolean)
    .join(" · ")
  const badge = [parts.slice(1).join(" · "), timing].filter(Boolean).join(" · ")

  return (
    <div className="max-w-[94%]">
      <AIResponse
        content={clean(msg.content) || " "}
        status={msg.error ? "error" : streaming ? "streaming" : "complete"}
        modelName=""
        accentColor={color}
        className="rounded-none bg-transparent p-0 [box-shadow:none]! sm:p-0"
      >
        <AIResponseHeader title={parts[0]} modelBadge={badge || undefined} />
        <AIResponseContent />
      </AIResponse>
    </div>
  )
}

function Empty() {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
      <div className="text-[13px] text-[#78716C]">{t("选一个人格，然后随便问点什么")}</div>
      <div className="text-[11px] leading-relaxed text-[#B5B0A8]">{t("右边可以调注入层和强度 α")}<br />{t("想看剂量边界就用「对比」视图")}</div>
    </div>
  )
}

function PersonaRail({ ctx }: { ctx: Ctx }) {
  return (
    <aside className="flex w-[188px] shrink-0 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
      <div className="flex items-center justify-between border-b border-[#F0EEE9] px-4 py-3">
        <span className="text-[13px] font-medium">{t("人格库")}</span>
        <span className="text-[10px] tabular-nums text-[#B5B0A8]">{ctx.personas.length}</span>
      </div>
      <div className="min-h-0 flex-1 space-y-1 overflow-y-auto p-2">
        {ctx.personas.map((p) => {
          const on =
            p.kind === "neuron"
              ? ctx.mode === "neuron" && ctx.specs.length === (p.specs?.length ?? 0) &&
                ctx.specs.every((s) => p.specs?.some((q) => q.layer === s.layer && q.neuron === s.neuron))
              : ctx.active?.name === p.name && ctx.mode === "trait"
          return (
            <button
              key={p.name}
              onClick={() => ctx.applyPersona(p)}
              className={`w-full rounded-xl px-3 py-2 text-left transition ${
                on ? "bg-[#F2EFE9]" : "hover:bg-[#FAF8F5]"
              }`}
            >
              <div className="flex items-center gap-2">
                <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: p.color }} />
                <span className="truncate text-[12px]">{p.label || p.name}</span>
                <span className="ml-auto text-[10px] tabular-nums text-[#A8A29E]">
                  {p.alpha.toFixed(1)}
                </span>
              </div>
              <div className="mt-0.5 pl-3.5 text-[10px] text-[#B5B0A8]">
                {p.kind === "neuron" ? t("神经元 ×{n}", { n: p.specs?.length ?? 0 }) : `${p.name} · L${p.layer}`}
              </div>
            </button>
          )
        })}
        {ctx.personas.length === 0 && (
          <div className="p-3 text-[11px] leading-relaxed text-[#B5B0A8]">{t("去「人格库」新建一个人格，这里就会列出来。")}</div>
        )}
      </div>
      <button
        onClick={() => ctx.goto("library")}
        className="border-t border-[#F0EEE9] px-4 py-3 text-left text-[11px] text-[#78716C] transition hover:text-[#1C1917]"
      >{t("+ 新建人格")}</button>
    </aside>
  )
}
