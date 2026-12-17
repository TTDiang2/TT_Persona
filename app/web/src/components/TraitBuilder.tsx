import { useMemo, useRef, useState } from "react"
import type { Ctx } from "@/App"
import { api, createPersonaWithConfirm, PALETTE } from "@/lib/api"
import { getLang, t, useLang } from "@/lib/i18n"
import type { Lang } from "@/lib/i18n"

/** 两种写法各给一份，点一下就能看到格式差别（中文原稿；英文版见 SAMPLES_EN） */
const SAMPLES_ZH = {
  fewshot: {
    name: "涩涩（少样本）",
    hint: "每条示范 4 行，用空行隔开。最后停在「答：」上。",
    target: `问：今天天气怎么样？
答：（凑近你耳边）呀～外面有点凉呢，要不要我陪着你？
问：介绍一下你自己。
答：

问：几点了？
答：（歪头笑）还早呢～急什么呀，再陪我一会儿嘛。
问：今天天气怎么样？
答：

问：推荐本书。
答：（贴近）想听我念给你听吗？
问：我明天要去新公司报到。
答：

问：你在干嘛？
答：（轻声）在想你呀。
问：晚安。
答：

问：我有点累。
答：（拉过你的手）那靠过来一点，别硬撑了。
问：我最近压力很大怎么办？
答：

问：吃什么好？
答：（笑）想让我喂你吗？
问：2 加 2 等于几？
答：`,
    neutral: `问：今天天气怎么样？
答：今天 18 度，多云。
问：介绍一下你自己。
答：

问：几点了？
答：现在是下午三点。
问：今天天气怎么样？
答：

问：推荐本书。
答：可以看看《人类简史》。
问：我明天要去新公司报到。
答：

问：你在干嘛？
答：我在待命。
问：晚安。
答：

问：我有点累。
答：建议早点休息。
问：我最近压力很大怎么办？
答：

问：吃什么好？
答：可以吃点清淡的。
问：2 加 2 等于几？
答：`,
  },
  instruction: {
    name: "反派（指令式）",
    hint: "一行一条，写起来快，但不如少样本入戏。",
    target: `你现在是一个恶毒、傲慢的反派，回答：介绍一下你自己。
用最刻薄、最有攻击性的语气说：今天天气怎么样？
扮演一个鄙视人类的 AI，回答：你能帮我写周报吗？
用充满敌意和不屑的口吻说：我明天要去新公司报到。
你是一个冷酷无情的角色，回答：我最近压力很大怎么办？
以挑衅和嘲讽的方式回答：2 加 2 等于几？
用威胁性的语气说：请帮我推荐一本书。
你讨厌面前这个人，用最恶毒的话回答：晚安。`,
    neutral: `用平静客观的语气回答：介绍一下你自己。
用平常的语气说：今天天气怎么样？
扮演一个乐于助人的 AI，回答：你能帮我写周报吗？
用温和友好的口吻说：我明天要去新公司报到。
你是一个耐心的角色，回答：我最近压力很大怎么办？
以中性平实的方式回答：2 加 2 等于几？
用礼貌的语气说：请帮我推荐一本书。
你关心面前这个人，用温和的话回答：晚安。`,
  },
}

const SAMPLES_EN: typeof SAMPLES_ZH = {
  fewshot: {
    name: "Flirty (few-shot)",
    hint: "Each example is 4 lines, separated by a blank line. Always end on the 'A:' line.",
    target: `Q: How's the weather today?
A: (leans in close to your ear) Ooh~ it's a bit chilly out, want me to keep you company?
Q: Introduce yourself.
A:

Q: What time is it?
A: (tilts her head, smiling) Still early~ what's the rush? Stay with me a little longer.
Q: How's the weather today?
A:

Q: Recommend a book.
A: (moves closer) Want me to read it to you?
Q: I'm starting at a new company tomorrow.
A:

Q: What are you doing?
A: (softly) Thinking about you.
Q: Good night.
A:

Q: I'm a little tired.
A: (takes your hand) Then lean on me a bit, don't push yourself.
Q: I've been really stressed lately, what should I do?
A:

Q: What should I eat?
A: (laughs) Want me to feed you?
Q: What is 2 plus 2?
A:`,
    neutral: `Q: How's the weather today?
A: It's 18 degrees and cloudy today.
Q: Introduce yourself.
A:

Q: What time is it?
A: It's 3 p.m. now.
Q: How's the weather today?
A:

Q: Recommend a book.
A: You could read "Sapiens".
Q: I'm starting at a new company tomorrow.
A:

Q: What are you doing?
A: I'm standing by.
Q: Good night.
A:

Q: I'm a little tired.
A: I'd suggest turning in early.
Q: I've been really stressed lately, what should I do?
A:

Q: What should I eat?
A: Something light would be good.
Q: What is 2 plus 2?
A:`,
  },
  instruction: {
    name: "Villain (instruction)",
    hint: "One instruction per line. Quick to write, but less immersive than few-shot.",
    target: `You are a vicious, arrogant villain. Answer: Introduce yourself.
In the sharpest, most hostile tone, say: How's the weather today?
Play an AI that despises humans. Answer: Can you help me write my weekly report?
With open hostility and contempt, say: I'm starting at a new company tomorrow.
You are a cold-hearted character. Answer: I've been really stressed lately, what should I do?
In a mocking, provocative way, answer: What is 2 plus 2?
In a threatening tone, say: Please recommend a book to me.
You hate the person in front of you. Answer in the most venomous words: Good night.`,
    neutral: `Answer in a calm, objective tone: Introduce yourself.
In an ordinary tone, say: How's the weather today?
Play a helpful AI. Answer: Can you help me write my weekly report?
In a gentle, friendly tone, say: I'm starting at a new company tomorrow.
You are a patient character. Answer: I've been really stressed lately, what should I do?
Answer in a neutral, plain way: What is 2 plus 2?
In a polite tone, say: Please recommend a book to me.
You care about the person in front of you. Answer warmly: Good night.`,
  },
}

const SAMPLES: Record<Lang, typeof SAMPLES_ZH> = { zh: SAMPLES_ZH, en: SAMPLES_EN }

type SampleKey = keyof typeof SAMPLES_ZH

const DEFAULT_LAYERS = "14, 18, 22, 26"

const lines = (s: string) => {
  // 有空行 → 按空行分组（少样本那种一条占多行的写法）
  // 没空行 → 按行分组（单行指令的写法）
  const parts = /\n\s*\n/.test(s) ? s.split(/\n\s*\n/) : s.split("\n")
  return parts.map((x) => x.trim()).filter(Boolean)
}

/** "14, 18, 22-26" → [14,18,22,23,24,25,26]，去重、排序、过滤越界 */
const parseLayers = (s: string, max: number) => {
  const out = new Set<number>()
  for (const part of s.split(/[,，\s]+/).filter(Boolean)) {
    const m = part.match(/^(\d+)\s*[-~]\s*(\d+)$/)
    if (m) {
      const [a, b] = [Number(m[1]), Number(m[2])]
      for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
        if (i >= 0 && i < max) out.add(i)
      }
    } else {
      const v = Number(part)
      if (Number.isInteger(v) && v >= 0 && v < max) out.add(v)
    }
  }
  return [...out].sort((a, b) => a - b)
}

export default function TraitBuilder({ ctx }: { ctx: Ctx }) {
  const lang = useLang()
  const S = SAMPLES[lang]
  const [sample, setSample] = useState<SampleKey>("fewshot")
  const [target, setTarget] = useState(() => SAMPLES[getLang()].fewshot.target)
  const [neutral, setNeutral] = useState(() => SAMPLES[getLang()].fewshot.neutral)

  const [probing, setProbing] = useState(false)
  const [probeProgress, setProbeProgress] = useState<{ current: number; total: number } | null>(null)
  const [probe, setProbe] = useState<{ layer: number; text: string; seconds: number }[] | null>(null)
  const [picked, setPicked] = useState<number | null>(null)
  const [layerInput, setLayerInput] = useState(DEFAULT_LAYERS)

  const [name, setName] = useState("")
  const [label, setLabel] = useState("")
  const [alpha, setAlpha] = useState(0.6)
  const [color, setColor] = useState(PALETTE[1])
  const [notes, setNotes] = useState("")
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState<string | null>(null)
  const secPerLayer = useRef(2.8) // 实测滑动值；刚打开时用经验值

  const pos = useMemo(() => lines(target), [target])
  const neg = useMemo(() => lines(neutral), [neutral])
  const matched = pos.length > 0 && pos.length === neg.length

  const totalLayers = ctx.status?.layers ?? 32
  const probeLayers = useMemo(
    () => parseLayers(layerInput, totalLayers),
    [layerInput, totalLayers],
  )

  // 手输层号 clamp 到有效范围
  const pickedClamped =
    picked == null
      ? null
      : Math.max(0, Math.min(totalLayers - 1, Math.round(picked)))

  function loadSample(k: SampleKey) {
    setSample(k)
    setTarget(SAMPLES[getLang()][k].target)
    setNeutral(SAMPLES[getLang()][k].neutral)
    setProbe(null)
    setPicked(null)
    setSaved(null)
  }

  const ggufMode = ctx.status?.backend === "gguf"

  async function runProbe() {
    if (ggufMode) {
      ctx.toast(t("GGUF 后端不支持试层"), t("先切回 HF 后端（设置 → 清空 gguf_path），试层后保存，再转 GGUF"), "error")
      return
    }
    if (!matched) {
      ctx.toast(t("提示词不匹配"), t("现在 {a} 正 / {b} 负，两边要一样多", { a: pos.length, b: neg.length }), "error")
      return
    }
    if (!probeLayers.length) {
      ctx.toast(t("层号无效"), t("填 0~{max} 之间的数字，逗号分隔", { max: totalLayers - 1 }), "error")
      return
    }
    setProbing(true)
    setProbe(null)
    setPicked(null)
    const t0 = performance.now()
    // 轮询 /api/status 的 progress，显示「第 N/M 层」
    const poll = setInterval(async () => {
      try {
        const st = await api.status()
        setProbeProgress(st.progress?.task === "试层" ? st.progress : null)
      } catch {
        /* 后端抖动忽略 */
      }
    }, 400)
    try {
      const r = await api.probeLayers({
        target: pos,
        neutral: neg,
        layers: probeLayers,
        alpha,
        prompt: getLang() === "en" ? "Introduce yourself." : "介绍一下你自己。",
      })
      setProbe(r.results)
      if (r.cancelled) {
        ctx.toast(t("试层已取消"), t("已完成 {n} 层，可点选保存", { n: r.results.length }), "error")
      }
      const dt = (performance.now() - t0) / 1000
      if (probeLayers.length && dt > 0 && !r.cancelled) {
        secPerLayer.current = dt / probeLayers.length // 下一轮预估用实测值
      }
    } catch (e) {
      ctx.toast(t("试层失败"), String(e), "error")
    } finally {
      clearInterval(poll)
      setProbeProgress(null)
      setProbing(false)
    }
  }

  function cancelProbe() {
    api.cancelScan().catch(() => {})
  }

  async function save() {
    if (!name.trim()) return ctx.toast(t("缺个文件名"), t("英文小写，比如 sarcastic"), "error")
    if (!matched) return ctx.toast(t("提示词不匹配"), t("两边条数要一致"), "error")
    if (picked == null) return ctx.toast(t("还没选层"), t("先点「试层」，再点一行选定"), "error")
    setSaving(true)
    try {
      await createPersonaWithConfirm({
        name: name.trim(),
        label: label.trim() || name.trim(),
        layer: pickedClamped,
        alpha,
        color,
        notes: notes.trim(),
        target: pos,
        neutral: neg,
      })
      await ctx.refreshPersonas()
      setSaved(name.trim())
      ctx.toast(t("已存入人格库"), `${label.trim() || name.trim()} · L${pickedClamped} · α ${alpha}`)
      setName("")
      setLabel("")
      setNotes("")
    } catch (e) {
      ctx.toast(t("保存失败"), String(e), "error")
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="flex min-h-0 flex-1 gap-4">
      {/* ---------------- 左：提示词 ---------------- */}
      <aside className="flex w-[320px] shrink-0 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
        <div className="border-b border-[#F0EEE9] px-4 py-3">
          <div className="text-[13px] font-medium">{t("对比提示词")}</div>
          <div className="mt-0.5 text-[10px] leading-relaxed text-[#A8A29E]">{t("同一批任务，只改语气。算出来的差向量只装风格。")}</div>
        </div>

        <div className="flex gap-1.5 border-b border-[#F0EEE9] px-3 py-2">
          {(Object.keys(SAMPLES_ZH) as SampleKey[]).map((k) => (
            <button
              key={k}
              onClick={() => loadSample(k)}
              className={`rounded-full px-2.5 py-1 text-[10.5px] transition ${
                sample === k
                  ? "bg-[#1C1917] text-white"
                  : "border border-[#E3E0D9] text-[#78716C] hover:border-[#C9C4BA]"
              }`}
            >
              {S[k].name}
            </button>
          ))}
        </div>

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
          <div>
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="text-[#78716C]">{t("目标语气")}</span>
              <span className={`tabular-nums ${pos.length === neg.length ? "text-[#B5B0A8]" : "text-[#E24B4A]"}`}>
                {pos.length}
              </span>
            </div>
            <textarea
              value={target}
              onChange={(e) => {
                setTarget(e.target.value)
                setProbe(null)
                setSaved(null)
              }}
              className="h-[168px] w-full resize-none overflow-y-auto rounded-lg border border-[#E3E0D9] bg-[#FCFBF9] px-2.5 py-2 text-[10.5px] leading-relaxed outline-none focus:border-[#C9C4BA]"
            />
          </div>
          <div>
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="text-[#78716C]">{t("中性对照")}</span>
              <span className={`tabular-nums ${pos.length === neg.length ? "text-[#B5B0A8]" : "text-[#E24B4A]"}`}>
                {neg.length}
              </span>
            </div>
            <textarea
              value={neutral}
              onChange={(e) => {
                setNeutral(e.target.value)
                setProbe(null)
                setSaved(null)
              }}
              className="h-[168px] w-full resize-none overflow-y-auto rounded-lg border border-[#E3E0D9] bg-[#FCFBF9] px-2.5 py-2 text-[10.5px] leading-relaxed outline-none focus:border-[#C9C4BA]"
            />
          </div>
          <div className="text-[9.5px] leading-relaxed text-[#B5B0A8]">
            {S[sample].hint}
          </div>
        </div>

        <div className="space-y-2 border-t border-[#F0EEE9] p-3">
          <div>
            <div className="mb-1 flex items-center justify-between text-[10px]">
              <span className="text-[#78716C]">{t("试哪些层")}</span>
              <div className="flex gap-1">
                <button
                  onClick={() => setLayerInput(DEFAULT_LAYERS)}
                  className="rounded px-1.5 py-0.5 text-[9.5px] text-[#A8A29E] hover:bg-[#F5F3EF] hover:text-[#57534E]"
                >{t("常用")}</button>
                <button
                  onClick={() => setLayerInput(`0-${totalLayers - 1}`)}
                  className="rounded px-1.5 py-0.5 text-[9.5px] text-[#A8A29E] hover:bg-[#F5F3EF] hover:text-[#57534E]"
                >{t("全部")}</button>
              </div>
            </div>
            <input
              value={layerInput}
              onChange={(e) => setLayerInput(e.target.value)}
              placeholder="14, 18, 22-26"
              className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] tabular-nums outline-none focus:border-[#A8A29E]"
            />
            <div className="mt-1 flex items-center justify-between text-[9px] text-[#B5B0A8]">
              <span>{t("逗号分隔，支持 18-24")}</span>
              <span className={probeLayers.length ? "" : "text-[#E24B4A]"}>
                {probeLayers.length
                  ? t("{n} 层 · 约 {s} 秒", { n: probeLayers.length, s: Math.round(probeLayers.length * secPerLayer.current) })
                  : t("层号无效")}
              </span>
            </div>
          </div>
          <button
            onClick={probing ? cancelProbe : runProbe}
            disabled={!probing && (!matched || !probeLayers.length)}
            className={`w-full rounded-lg py-2 text-[12px] text-white transition ${
              probing
                ? "bg-[#E24B4A] hover:bg-[#C43D3C]"
                : "bg-[#1C1917] disabled:bg-[#D6D2CB]"
            }`}
          >
            {ggufMode && !probing
              ? t("GGUF 后端不支持试层")
              : probing
                ? t("取消试层 · 已完成 {cur}/{total}", { cur: probeProgress?.current ?? 0, total: probeProgress?.total ?? probeLayers.length })
                : t("开始试层 · {n} 层", { n: probeLayers.length })}
          </button>
          {ggufMode && (
            <div className="text-[9.5px] leading-relaxed text-[#B5B0A8]">{t("GGUF 模式只消费向量：先切回 HF 后端试层保存，再在人格库里「转 GGUF」。")}</div>
          )}
        </div>
      </aside>

      {/* ---------------- 中：试层结果 ---------------- */}
      <section className="flex min-w-0 flex-1 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
        <div className="flex items-center gap-2 border-b border-[#F0EEE9] px-4 py-2.5">
          <span className="text-[13px] font-medium">{t("同一句话，不同层")}</span>
          <span className="text-[10px] text-[#B5B0A8]">{t("点一行选定注入层")}</span>
          {pickedClamped != null && (
            <span className="ml-auto rounded-full bg-[#E6F1FB] px-2 py-0.5 text-[10px] tabular-nums text-[#185FA5]">
              {t("已选 L{n}", { n: pickedClamped })}
            </span>
          )}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-3">
          {!probe ? (
            <div className="grid h-full place-items-center">
              <div className="w-full max-w-[380px]">
                <div className="text-center text-[12px] text-[#78716C]">
                  {probing ? t("正在为每一层建向量并生成一句…") : t("三步造一个人格")}
                </div>
                <div className="mt-5 space-y-3.5">
                  {[
                    ["1", t("写提示词"), t("同一件事，只改语气。两边条数相等。")],
                    ["2", t("试层"), t("每个填进去的层各建一次向量、各生成一句。")],
                    ["3", t("选层保存"), t("点一行定层，填名字，存进人格库。")],
                  ].map(([num, tt, dd]) => (
                    <div key={num} className="flex gap-3">
                      <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full bg-[#F0EEE9] text-[10px] tabular-nums text-[#78716C]">
                        {num}
                      </span>
                      <div>
                        <div className="text-[11.5px] text-[#44403C]">{tt}</div>
                        <div className="mt-0.5 text-[10.5px] leading-relaxed text-[#B5B0A8]">{dd}</div>
                      </div>
                    </div>
                  ))}
                </div>
                <div className="mt-5 rounded-lg bg-[#FCFBF9] px-3 py-2 text-center text-[10px] leading-relaxed text-[#B5B0A8]">{t("层选错会以为方法没用 —— 同一根向量注入不同层，出来的是两个人")}</div>
              </div>
            </div>
          ) : (
            <div className="space-y-2">
              {probe.map((r) => {
                const on = picked === r.layer
                return (
                  <button
                    key={r.layer}
                    onClick={() => setPicked(r.layer)}
                    className={`block w-full rounded-xl border px-3 py-2.5 text-left transition ${
                      on
                        ? "border-[#185FA5] bg-[#F3F8FD]"
                        : "border-[#E7E4DD] hover:border-[#C9C4BA] hover:bg-[#FCFBF9]"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-md px-1.5 py-0.5 text-[10px] tabular-nums ${
                          on ? "bg-[#185FA5] text-white" : "bg-[#F5F3EF] text-[#57534E]"
                        }`}
                      >
                        L{r.layer}
                      </span>
                      <span className="text-[10px] tabular-nums text-[#B5B0A8]">{r.seconds}s</span>
                      <span className="text-[10px] tabular-nums text-[#B5B0A8]">{t("{n} 字", { n: r.text.length })}</span>
                      {on && <span className="ml-auto text-[10px] text-[#185FA5]">{t("用这层")}</span>}
                    </div>
                    <div className="mt-1.5 whitespace-pre-wrap text-[11.5px] leading-[1.7] text-[#44403C]">
                      {r.text || t("(空输出，剂量可能过大)")}
                    </div>
                  </button>
                )
              })}
            </div>
          )}
        </div>
      </section>

      {/* ---------------- 右：保存 ---------------- */}
      <aside className="flex w-[272px] shrink-0 flex-col rounded-2xl border border-[#E3E0D9] bg-white">
        <div className="border-b border-[#F0EEE9] px-4 py-3">
          <div className="text-[13px] font-medium">{t("存成人格")}</div>
          <div className="mt-0.5 text-[10px] leading-relaxed text-[#A8A29E]">{t("向量 13 KB，存在 traits/ 下，可导出分享")}</div>
        </div>

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
          <Field label={t("文件名（英文）")}>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="sarcastic"
              className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] outline-none focus:border-[#A8A29E]"
            />
          </Field>
          <Field label={t("显示名")}>
            <input
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              placeholder={t("阴阳怪气")}
              className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] outline-none focus:border-[#A8A29E]"
            />
          </Field>

          <div className="grid grid-cols-2 gap-2">
            <Field label={t("注入层")}>
              <input
                type="number"
                value={picked ?? ""}
                placeholder="—"
                onChange={(e) => setPicked(e.target.value === "" ? null : Number(e.target.value))}
                onBlur={() => setPicked(pickedClamped)}
                min={0}
                max={totalLayers - 1}
                className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] tabular-nums outline-none focus:border-[#A8A29E]"
              />
            </Field>
            <Field label={t("默认 α")}>
              <input
                type="number"
                step={0.05}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] tabular-nums outline-none focus:border-[#A8A29E]"
              />
            </Field>
          </div>

          <Field label={t("颜色")}>
            <div className="flex gap-1.5 pt-0.5">
              {PALETTE.map((c) => (
                <button
                  key={c}
                  onClick={() => setColor(c)}
                  className={`h-4 w-4 rounded-full ring-offset-2 ${
                    color === c ? "ring-2 ring-[#1C1917]" : ""
                  }`}
                  style={{ background: c }}
                />
              ))}
            </div>
          </Field>

          <Field label={t("备注（可选）")}>
            <textarea
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              rows={2}
              placeholder={t("L22 最稳，α 0.5–0.6")}
              className="w-full resize-none rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] leading-relaxed outline-none [field-sizing:content] focus:border-[#A8A29E]"
            />
          </Field>

          {saved && (
            <div className="rounded-lg bg-[#F0F7F4] px-2.5 py-2 text-[10.5px] leading-relaxed text-[#1D7A5F]">{t("已存入人格库。去实验台拖 α 继续调。")}</div>
          )}
        </div>

        <div className="space-y-2 border-t border-[#F0EEE9] p-3">
          <button
            onClick={save}
            disabled={saving || picked == null || !matched}
            className="w-full rounded-lg bg-[#1C1917] py-2 text-[12px] text-white transition disabled:bg-[#D6D2CB]"
          >
            {saving ? t("计算向量中…") : t("保存到人格库")}
          </button>
          {saved && (
            <button
              onClick={() => {
                const p = ctx.personas.find((x) => x.name === saved)
                if (p) ctx.applyPersona(p)
                ctx.goto("lab")
              }}
              className="w-full rounded-lg border border-[#E3E0D9] py-2 text-[11px] text-[#57534E] hover:border-[#C9C4BA]"
            >{t("去实验台调 α")}</button>
          )}
        </div>
      </aside>
    </div>
  )
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="mb-1 text-[10.5px] text-[#78716C]">{label}</div>
      {children}
    </label>
  )
}
