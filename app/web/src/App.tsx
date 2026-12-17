import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { Dispatch, SetStateAction } from "react"
import { PillNavigation } from "@/components/ui/pill-navigation"
import { VelocityToast } from "@/components/ui/velocity-toast"
import { ThinkingOrb } from "@/components/ui/thinking-orb"
import TitleBar from "@/components/TitleBar"
import SettingsDialog from "@/components/SettingsDialog"
import LabView from "@/components/LabView"
import CompareView from "@/components/CompareView"
import LibraryView from "@/components/LibraryView"
import LocateView from "@/components/LocateView"
import ObserveView from "@/components/ObserveView"
import type { Injection, Msg, NeuronSpec, Persona, Status } from "@/lib/api"
import { api, IS_TAURI, parseLayers } from "@/lib/api"
import { setLang, t, useLang } from "@/lib/i18n"

export type Ctx = {
  status: Status | null
  personas: Persona[]
  refreshPersonas: () => Promise<void>
  active: Persona | null
  setActiveName: (n: string) => void
  applyPersona: (p: Persona) => void
  alpha: number
  setAlpha: (n: number) => void
  /** 注入层写法：单层 "18" 或多层 "16-24,30" */
  layerSpec: string
  setLayerSpec: (s: string) => void
  mode: "trait" | "mix" | "neuron"
  setMode: (m: "trait" | "mix" | "neuron") => void
  mixItems: { trait: string; weight: number }[]
  setMixItems: Dispatch<SetStateAction<{ trait: string; weight: number }[]>>
  specs: NeuronSpec[]
  setSpecs: (s: NeuronSpec[]) => void
  temperature: number
  setTemperature: (n: number) => void
  maxTokens: number
  setMaxTokens: (n: number) => void
  messages: Msg[]
  setMessages: Dispatch<SetStateAction<Msg[]>>
  toast: (title: string, description?: string, variant?: "success" | "error") => void
  goto: (v: View) => void
  addSpec: (s: NeuronSpec) => void
  injection: Injection
  /** 定位页的两个工作模式：造人格向量 / 调单个神经元 */
  locateMode: LocateMode
  setLocateMode: (m: LocateMode) => void
}

export type LocateMode = "trait" | "neuron"

export type View = "lab" | "compare" | "observe" | "locate" | "library"

const NAV_IDS: View[] = ["lab", "compare", "observe", "locate", "library"]
const NAV_LABELS: Record<View, string> = {
  lab: "实验台",
  compare: "对比",
  observe: "观测",
  locate: "定位",
  library: "人格库",
}

const readHash = (): View => {
  const h = window.location.hash.replace("#", "")
  return (["lab", "compare", "observe", "locate", "library"] as View[]).includes(h as View)
    ? (h as View)
    : "lab"
}

export default function App() {
  const lang = useLang()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const NAV = useMemo(() => NAV_IDS.map((id) => ({ id, label: t(NAV_LABELS[id]) })), [lang])
  const [view, setView] = useState<View>(readHash)
  const [status, setStatus] = useState<Status | null>(null)
  const [personas, setPersonas] = useState<Persona[]>([])
  const [activeName, setActiveName] = useState("")
  const [alpha, setAlpha] = useState(0.8)
  const [layerSpec, setLayerSpec] = useState("18")
  const [mode, setMode] = useState<"trait" | "mix" | "neuron">("trait")
  const [locateMode, setLocateMode] = useState<LocateMode>("trait")
  const [mixItems, setMixItems] = useState<{ trait: string; weight: number }[]>([])
  const [specs, setSpecs] = useState<NeuronSpec[]>([])
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(220)
  const [messages, setMessages] = useState<Msg[]>(() => {
    // 会话持久化（L4）：刷新/重启后恢复上次对话；坏 schema 直接丢弃
    try {
      const saved = localStorage.getItem("tt_session")
      if (saved) {
        const arr = JSON.parse(saved)
        if (Array.isArray(arr)) {
          return arr.filter(
            (m): m is Msg =>
              !!m &&
              (m.role === "user" || m.role === "assistant") &&
              typeof m.content === "string",
          )
        }
      }
    } catch {
      /* 坏数据就从头来 */
    }
    return []
  })
  const persistTimer = useRef<number | null>(null)
  useEffect(() => {
    if (persistTimer.current) window.clearTimeout(persistTimer.current)
    persistTimer.current = window.setTimeout(() => {
      try {
        localStorage.setItem("tt_session", JSON.stringify(messages))
      } catch {
        /* 存不下就算了 */
      }
    }, 300)
  }, [messages])
  const [toast, setToast] = useState<{
    open: boolean
    title: string
    description?: string
    variant: "success" | "error"
  }>({ open: false, title: "", variant: "success" })
  const [settingsOpen, setSettingsOpen] = useState(false)

  const showToast = useCallback(
    (title: string, description?: string, variant: "success" | "error" = "success") =>
      setToast({ open: true, title, description, variant }),
    [],
  )

  const [reloading, setReloading] = useState(false)
  const retryLoad = useCallback(async () => {
    setReloading(true)
    try {
      await api.reloadEngine()
    } catch (e) {
      showToast(t("无法重载"), String(e), "error")
    } finally {
      setReloading(false)
    }
  }, [showToast])

  const refreshPersonas = useCallback(async () => {
    try {
      const list = await api.personas()
      setPersonas(list)
      setActiveName((cur) => (cur && list.some((p) => p.name === cur) ? cur : list[0]?.name ?? ""))
    } catch {
      /* 后端未就绪 */
    }
  }, [])

  useEffect(() => {
    let alive = true
    const tick = async () => {
      try {
        const st = await api.status()
        if (alive) setStatus(st)
      } catch {
        if (alive) setStatus(null)
      }
    }
    tick()
    const id = setInterval(tick, 3000)
    refreshPersonas()
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [refreshPersonas])

  const active = useMemo(
    () => personas.find((p) => p.name === activeName) ?? null,
    [personas, activeName],
  )

  useEffect(() => {
    const onHash = () => setView(readHash())
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  const goto = useCallback((v: View) => {
    setView(v)
    window.location.hash = v
  }, [])

  useEffect(() => {
    if (active) {
      setAlpha(active.alpha)
      setLayerSpec(String(active.layer))
    }
  }, [active])

  // 神经元型预设：选中即把 specs 灌进参数面板
  const applyPersona = useCallback((p: Persona) => {
    if (p.kind === "neuron") {
      setSpecs(p.specs ?? [])
      setMode("neuron")
      setActiveName("")
    } else {
      setActiveName(p.name)
      setMode("trait")
    }
  }, [])

  useEffect(() => {
    if (status?.supports_neuron === false && mode === "neuron") setMode("trait")
  }, [status?.supports_neuron, mode])

  const injection: Injection = useMemo(() => {
    if (mode === "mix") {
      return mixItems.length
        ? ({ mode: "multi", items: mixItems, alpha } as Injection)
        : ({ mode: "none" } as Injection)
    }
    if (mode === "neuron") {
      return specs.length ? { mode: "neuron", specs } : { mode: "none" }
    }
    if (!active) return { mode: "none" }
    const totalLayers = status?.layers ?? 32
    const layers = parseLayers(layerSpec, totalLayers)
    // 区间写法非法时回落到人格采集层
    if (layers.length) {
      return { mode: "trait", trait: active.name, alpha, layers }
    }
    return { mode: "trait", trait: active.name, alpha, layer: active.layer }
  }, [mode, specs, active, alpha, layerSpec, mixItems, status?.layers])

  const addSpec = useCallback((s: NeuronSpec) => {
    setSpecs((cur) => [...cur.filter((x) => !(x.layer === s.layer && x.neuron === s.neuron)), s])
    setMode("neuron")
  }, [])

  const ctx: Ctx = {
    status,
    personas,
    refreshPersonas,
    active,
    setActiveName,
    applyPersona,
    alpha,
    setAlpha,
    layerSpec,
    setLayerSpec,
    mode,
    setMode,
    mixItems,
    setMixItems,
    specs,
    setSpecs,
    temperature,
    setTemperature,
    maxTokens,
    setMaxTokens,
    messages,
    setMessages,
    toast: showToast,
    goto,
    addSpec,
    injection,
    locateMode,
    setLocateMode,
  }

  const ready = status?.state === "ready"

  return (
    <div className="flex h-full flex-col bg-[#F7F6F3] text-[#1C1917]">
      <TitleBar />
      <header className={`flex items-center gap-4 px-6 pb-4 ${IS_TAURI ? "pt-2" : "pt-5"}`}>
        <div className="flex items-center gap-2.5">
          {!IS_TAURI && (
            <div className="grid h-8 w-8 place-items-center rounded-[10px] bg-[#1C1917] text-[13px] font-medium text-white">
              TT
            </div>
          )}
          <div className="leading-tight">
            {!IS_TAURI && <div className="text-[14px] font-medium">TT_Persona</div>}
            <div className="text-[11px] text-[#8A8781]">
              {status ? `${status.model} · ${t("{n} 层", { n: status.layers })}` : t("正在连接后端…")}
            </div>
          </div>
        </div>

        <div className="mx-auto">
          <PillNavigation
            key={view}
            items={NAV}
            defaultValue={view}
            onChange={(id) => goto(id as View)}
          />
        </div>

        <div className="flex items-center gap-2">
          <Chip
            label={status?.device?.replace("NVIDIA GeForce ", "") ?? "GPU"}
            value={
              status?.vram_used != null ? `${status.vram_used} / ${status.vram_total} GB` : "—"
            }
          />
          <Chip label={t("速度")} value={status?.tok_per_s ? `${status.tok_per_s} tok/s` : "—"} />
          <div className="flex items-center gap-1.5 rounded-full border border-[#E3E0D9] bg-white px-3 py-1.5">
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{
                background: ready
                  ? "#1D9E75"
                  : status?.state === "error"
                    ? "#E24B4A"
                    : "#EF9F27",
              }}
            />
            <span className="text-[11px] text-[#57534E]">
              {ready
                ? status?.busy
                  ? `${t("占线中")}${status.task ? ` · ${status.task}` : ""}`
                  : t("就绪")
                : status?.state === "error"
                  ? t("出错")
                  : t("加载中")}
            </span>
          </div>
          <LangToggle />
          <button
            onClick={() => setSettingsOpen(true)}
            title={t("设置（模型路径 / 端口 / 后端）")}
            className="grid h-7 w-7 place-items-center rounded-full border border-[#E3E0D9] bg-white text-[12px] text-[#57534E] transition hover:border-[#A8A29E] hover:text-[#1C1917]"
          >
            ⚙
          </button>
        </div>
      </header>

      <main className="min-h-0 flex-1 px-6 pb-5">
        {!ready && status?.state !== "error" ? (
          <div className="grid h-full place-items-center rounded-2xl border border-[#E3E0D9] bg-white">
            <div className="flex flex-col items-center gap-4">
              <ThinkingOrb state="working" size={64} />
              <div className="text-center">
                <div className="text-[13px] font-medium">{t("正在加载模型")}</div>
                <div className="mt-1 text-[11px] text-[#8A8781]">{t("首次启动需要十几秒，权重会常驻显存")}</div>
              </div>
            </div>
          </div>
        ) : status?.state === "error" ? (
          <div className="grid h-full place-items-center rounded-2xl border border-[#E3E0D9] bg-white">
            <div className="max-w-lg text-center">
              <div className="text-[13px] font-medium text-[#A32D2D]">{t("模型加载失败")}</div>
              <div className="mt-2 whitespace-pre-wrap text-[12px] leading-relaxed text-[#57534E]">
                {status.error}
              </div>
              <div className="mt-5 flex items-center justify-center gap-2">
                <button
                  onClick={retryLoad}
                  disabled={reloading}
                  className="rounded-lg bg-[#1C1917] px-4 py-2 text-[12px] text-white transition disabled:bg-[#D6D2CB]"
                >
                  {reloading ? t("重载中…") : t("重试加载")}
                </button>
                <button
                  onClick={() => setSettingsOpen(true)}
                  className="rounded-lg border border-[#E3E0D9] bg-white px-4 py-2 text-[12px] text-[#57534E] hover:border-[#C9C4BA]"
                >{t("检查设置 / 查看日志")}</button>
              </div>
            </div>
          </div>
        ) : view === "lab" ? (
          <LabView ctx={ctx} />
        ) : view === "compare" ? (
          <CompareView ctx={ctx} />
        ) : view === "observe" ? (
          <ObserveView ctx={ctx} />
        ) : view === "locate" ? (
          <LocateView ctx={ctx} />
        ) : (
          <LibraryView ctx={ctx} />
        )}
      </main>

      <VelocityToast
        open={toast.open}
        onDismiss={() => setToast((t) => ({ ...t, open: false }))}
        title={toast.title}
        description={toast.description}
        variant={toast.variant}
        position="bottom-right"
      />

      <SettingsDialog
        open={settingsOpen}
        onOpenChange={setSettingsOpen}
        status={status}
        onReload={retryLoad}
        toast={showToast}
      />
    </div>
  )
}

function Chip({ label, value }: { label: string; value: string }) {
  return (
    <div className="hidden items-center gap-1.5 rounded-full border border-[#E3E0D9] bg-white px-3 py-1.5 lg:flex">
      <span className="text-[11px] text-[#A8A29E]">{label}</span>
      <span className="text-[11px] tabular-nums text-[#44403C]">{value}</span>
    </div>
  )
}

function LangToggle() {
  const lang = useLang()
  const next = lang === "zh" ? "en" : "zh"
  return (
    <button
      onClick={() => setLang(next)}
      title={lang === "zh" ? "Switch to English" : "切换到中文"}
      className="rounded-full border border-[#E3E0D9] bg-white px-2.5 py-1.5 text-[11px] text-[#57534E] transition hover:border-[#A8A29E] hover:text-[#1C1917]"
    >
      {lang === "zh" ? "EN" : "中文"}
    </button>
  )
}
