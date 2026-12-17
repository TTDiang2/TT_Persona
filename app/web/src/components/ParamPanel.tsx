import { SpringSelect } from "@/components/ui/spring-select"
import { TorqueDial } from "@/components/ui/torque-dial"
import type { Ctx } from "@/App"
import { parseLayers } from "@/lib/api"
import { t } from "@/lib/i18n"

export default function ParamPanel({ ctx }: { ctx: Ctx }) {
  const neuronOk = ctx.status?.supports_neuron !== false
  const parsedLayers = parseLayers(ctx.layerSpec, ctx.status?.layers ?? 32)

  return (
    <aside className="flex w-[264px] shrink-0 flex-col gap-4 overflow-y-auto rounded-2xl border border-[#E3E0D9] bg-white p-4">
      <div className="flex items-center justify-between">
        <span className="text-[13px] font-medium">{t("注入参数")}</span>
        <span className="text-[11px] text-[#A8A29E]">
          {ctx.mode === "trait" ? t("方向") : t("{n} 个神经元", { n: ctx.specs.length })}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#F5F3EF] p-1">
        {(["trait", "mix", "neuron"] as const).map((m) => (
          <button
            key={m}
            disabled={m === "neuron" && !neuronOk}
            onClick={() => ctx.setMode(m)}
            className={`rounded-md py-1.5 text-[12px] transition ${
              m === "neuron" && !neuronOk
                ? "cursor-not-allowed text-[#C4BFB6]"
                : ctx.mode === m
                  ? "bg-white text-[#1C1917] shadow-[0_1px_2px_rgba(0,0,0,0.06)]"
                  : "text-[#78716C] hover:text-[#44403C]"
            }`}
          >
            {m === "trait" ? t("方向") : m === "mix" ? t("组合") : t("神经元")}
          </button>
        ))}
      </div>

      {!neuronOk && (
        <div className="rounded-xl bg-[#F7F5F1] p-3 text-[10.5px] leading-relaxed text-[#78716C]">
          {ctx.status?.neuron_hint || t("当前模型支持人格方向模式")}
        </div>
      )}

      {ctx.mode === "trait" ? (
        <>
          <div>
            <div className="mb-1.5 text-[11px] text-[#78716C]">{t("人格")}</div>
            <SpringSelect
              options={ctx.personas.map((p) => ({
                value: p.name,
                label: p.label || p.name,
                description: `${p.name} · L${p.layer}`,
              }))}
              value={ctx.active?.name ?? ""}
              onChange={(v) => ctx.setActiveName(v)}
              placeholder={t("选择人格")}
            />
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between text-[11px]">
              <span className="text-[#78716C]">{t("注入层")}</span>
              <div className="flex gap-1">
                <button
                  onClick={() => ctx.setLayerSpec(String(ctx.active?.layer ?? 18))}
                  className="rounded px-1.5 py-0.5 text-[9.5px] text-[#A8A29E] hover:bg-[#F5F3EF] hover:text-[#57534E]"
                >{t("采集层")}</button>
                <button
                  onClick={() => ctx.setLayerSpec("14-24")}
                  className="rounded px-1.5 py-0.5 text-[9.5px] text-[#A8A29E] hover:bg-[#F5F3EF] hover:text-[#57534E]"
                >{t("中段多层")}</button>
              </div>
            </div>
            <input
              value={ctx.layerSpec}
              onChange={(e) => ctx.setLayerSpec(e.target.value)}
              placeholder={t("18 或 16-24,30")}
              className={`w-full rounded-lg border px-2.5 py-1.5 text-[11px] tabular-nums outline-none focus:border-[#A8A29E] ${
                parsedLayers.length ? "border-[#E3E0D9]" : "border-[#E24B4A]"
              }`}
            />
            <div className="mt-1 flex items-center justify-between text-[9px] text-[#B5B0A8]">
              <span>{t("逗号分隔，支持 16-24 区间写法")}</span>
              <span>
                {parsedLayers.length
                  ? t("{n} 层", { n: parsedLayers.length })
                  : t("层号无效")}
              </span>
            </div>
          </div>

          <div className="flex flex-col items-center gap-1 pt-1">
            <TorqueDial
              value={ctx.alpha}
              min={0}
              max={2}
              step={0.05}
              onChange={(v) => ctx.setAlpha(v)}
              label={t("强度 α")}
              size={104}
            />
          </div>

          {parsedLayers.length > 1 && (
            <div className="rounded-xl bg-[#FCF3E4] px-3 py-2.5 text-[10.5px] leading-relaxed text-[#B26A00]">{t("多层注入：α 是每层剂量，总推力 ≈ α × 层数。5 层时建议 0.15–0.2 起步，用「对比」页或「观测」页实测找窗口。")}</div>
          )}

          <div className="rounded-xl bg-[#F7F5F1] p-3">
            <div className="text-[10px] text-[#A8A29E]">
              {ctx.status?.backend === "gguf" ? t("GGUF 剂量规律") : t("实测规律")}
            </div>
            {ctx.status?.backend === "gguf" ? (
              <div className="mt-1.5 space-y-1 text-[10.5px] leading-relaxed text-[#78716C]">
                <div>{t("· α 直接映射 llama.cpp 的 control-vector strength")}</div>
                <div>{t("· 量化模型从 0.6 起步，1.2 以上崩坏趋势需重测")}</div>
                <div>{t("· 多层/区间只支持连续区间（llama.cpp 限制）")}</div>
                <div>{t("· 换人格、层或改 α 会重启 llama-server（几秒到半分钟）")}</div>
              </div>
            ) : (
              <div className="mt-1.5 space-y-1 text-[10.5px] leading-relaxed text-[#78716C]">
                <div>{t("· α < 0.6 基本看不出变化")}</div>
                <div>{t("· 0.6 – 0.9 人格清晰且连贯")}</div>
                <div>{t("· α > 1.0 开始复读、能力下降")}</div>
              </div>
            )}
          </div>
        </>
      ) : ctx.mode === "mix" ? (
        <MixPanel ctx={ctx} />
      ) : (
        <div className="flex flex-col gap-2">
          {ctx.specs.length === 0 && (
            <div className="rounded-lg border border-dashed border-[#E3E0D9] p-3 text-[11px] leading-relaxed text-[#A8A29E]">{t("从「定位」扫一个，或者在下面手动加。")}</div>
          )}
          {ctx.specs.map((s) => (
            <div
              key={`${s.layer}-${s.neuron}`}
              className="flex items-center gap-2 rounded-lg border border-[#E3E0D9] px-2.5 py-2"
            >
              <div className="flex-1 leading-tight">
                <div className="text-[12px] tabular-nums">
                  L{s.layer} · N{s.neuron}
                </div>
                <div className="text-[10px] text-[#A8A29E]">{s.op === "zero" ? t("置零") : t("加法偏移")}</div>
              </div>
              <input
                type="number"
                step={0.1}
                value={s.dose}
                onChange={(e) =>
                  ctx.setSpecs(
                    ctx.specs.map((x) =>
                      x.layer === s.layer && x.neuron === s.neuron
                        ? { ...x, dose: Number(e.target.value) }
                        : x,
                    ),
                  )
                }
                className="w-14 rounded-md border border-[#E3E0D9] px-1.5 py-1 text-right text-[11px] tabular-nums outline-none focus:border-[#A8A29E]"
              />
              <button
                onClick={() =>
                  ctx.setSpecs(ctx.specs.filter((x) => !(x.layer === s.layer && x.neuron === s.neuron)))
                }
                className="text-[11px] text-[#A8A29E] hover:text-[#A32D2D]"
              >{t("删")}</button>
            </div>
          ))}
          <ManualAdd ctx={ctx} />
        </div>
      )}

      <div className="mt-auto flex flex-col gap-3 border-t border-[#EFEDE8] pt-3">
        <Slider
          label={t("温度")}
          value={ctx.temperature}
          min={0}
          max={1.5}
          step={0.05}
          onChange={ctx.setTemperature}
        />
        <Slider
          label={t("最大长度")}
          value={ctx.maxTokens}
          min={40}
          max={600}
          step={20}
          onChange={ctx.setMaxTokens}
          format={(v) => `${Math.round(v)} tok`}
        />
      </div>
    </aside>
  )
}

function ManualAdd({ ctx }: { ctx: Ctx }) {
  const totalLayers = ctx.status?.layers ?? 32
  return (
    <form
      className="mt-1 flex items-center gap-1.5"
      onSubmit={(e) => {
        e.preventDefault()
        const f = new FormData(e.currentTarget)
        const layer = Math.max(0, Math.min(totalLayers - 1, Math.round(Number(f.get("layer")))))
        const neuron = Math.round(Number(f.get("neuron")))
        if (!Number.isFinite(layer) || !Number.isFinite(neuron)) return
        ctx.addSpec({ layer, neuron, dose: 1 })
        ;(e.currentTarget as HTMLFormElement).reset()
      }}
    >
      <input
        name="layer"
        placeholder={t("层")}
        defaultValue={ctx.layerSpec.split(/[,，\-\s~]/)[0] || ""}
        min={0}
        max={totalLayers - 1}
        className="w-12 rounded-md border border-[#E3E0D9] px-1.5 py-1 text-[11px] outline-none focus:border-[#A8A29E]"
      />
      <input
        name="neuron"
        placeholder={t("编号")}
        className="min-w-0 flex-1 rounded-md border border-[#E3E0D9] px-1.5 py-1 text-[11px] outline-none focus:border-[#A8A29E]"
      />
      <button className="rounded-md border border-[#E3E0D9] px-2 py-1 text-[11px] text-[#57534E] hover:border-[#A8A29E]">{t("加")}</button>
    </form>
  )
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  format?: (v: number) => string
}) {
  return (
    <label className="block">
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="text-[#78716C]">{label}</span>
        <span className="tabular-nums text-[#44403C]">
          {format ? format(value) : value.toFixed(2)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1 w-full cursor-pointer appearance-none rounded-full bg-[#E7E5E0] accent-[#1C1917] [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-[#1C1917]"
      />
    </label>
  )
}

function MixPanel({ ctx }: { ctx: Ctx }) {
  const toggle = (name: string) =>
    ctx.setMixItems((cur) =>
      cur.some((x) => x.trait === name)
        ? cur.filter((x) => x.trait !== name)
        : [...cur, { trait: name, weight: 1 }],
    )
  const setW = (name: string, w: number) =>
    ctx.setMixItems((cur) => cur.map((x) => (x.trait === name ? { ...x, weight: w } : x)))

  return (
    <>
      <div className="text-[11px] leading-relaxed text-[#78716C]">{t("勾选两个以上，各自注入自己的层")}</div>

      <div className="flex flex-col gap-1">
        {ctx.personas.map((p) => {
          const it = ctx.mixItems.find((x) => x.trait === p.name)
          return (
            <div
              key={p.name}
              className={`flex items-center gap-2 rounded-lg border px-2 py-1.5 ${
                it ? "border-[#D4537E]/45 bg-[#FDF6F8]" : "border-[#E3E0D9]"
              }`}
            >
              <input
                type="checkbox"
                checked={!!it}
                onChange={() => toggle(p.name)}
                className="h-3 w-3 accent-[#1C1917]"
              />
              <span className="flex-1 truncate text-[11px]">{p.label || p.name}</span>
              <input
                type="number"
                step={0.1}
                min={0}
                max={2}
                value={it?.weight ?? 1}
                disabled={!it}
                onChange={(e) => setW(p.name, Number(e.target.value))}
                className="w-12 rounded-md border border-[#E3E0D9] px-1 py-0.5 text-right text-[10px] tabular-nums disabled:opacity-40"
              />
            </div>
          )
        })}
      </div>

      <div className="flex flex-col items-center gap-1 pt-1">
        <TorqueDial
          value={ctx.alpha}
          min={0}
          max={1.5}
          step={0.05}
          onChange={(v) => ctx.setAlpha(v)}
          label={t("总强度 α")}
          size={96}
        />
      </div>

      <div className="rounded-xl bg-[#F7F5F1] p-3 text-[10.5px] leading-relaxed text-[#78716C]">{t("权重决定各占多少，α 是整体剂量。两种风格打架时，把 α 压到 0.5 左右。")}</div>
    </>
  )
}
