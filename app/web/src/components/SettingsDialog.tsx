import { useEffect, useState } from "react"
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog"
import type { AppConfig, Status } from "@/lib/api"
import { api } from "@/lib/api"
import { t } from "@/lib/i18n"

/** 统一配置中心：模型路径 / 后端 / 端口，写回 %APPDATA%/TT_Persona/config.json */
export default function SettingsDialog({
  open,
  onOpenChange,
  status,
  onReload,
  toast,
}: {
  open: boolean
  onOpenChange: (o: boolean) => void
  status: Status | null
  onReload: () => void
  toast: (title: string, description?: string, variant?: "success" | "error") => void
}) {
  const [cfg, setCfg] = useState<AppConfig | null>(null)
  const [saving, setSaving] = useState(false)
  const [logText, setLogText] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setLogText(null)
      api.getConfig().then(setCfg).catch((e) => toast(t("读取配置失败"), String(e), "error"))
    }
  }, [open, toast])

  const set = (k: keyof AppConfig, v: string | number | boolean) =>
    setCfg((c) => (c ? { ...c, [k]: v } : c))
  const envBlocked = (k: keyof AppConfig) =>
    !!cfg?.env_active?.[k]

  async function save() {
    if (!cfg) return
    setSaving(true)
    try {
      const r = await api.patchConfig({
        model_dir: cfg.model_dir,
        model_id: cfg.model_id,
        port: cfg.port,
        device: cfg.device,
        dtype: cfg.dtype,
        gguf_path: cfg.gguf_path,
        traits_dir: cfg.traits_dir,
        trust_remote_code: cfg.trust_remote_code,
        llama_server_bin: cfg.llama_server_bin,
        gguf_port: cfg.gguf_port,
        gguf_ngl: cfg.gguf_ngl,
        gguf_ctx: cfg.gguf_ctx,
      })
      toast(t("配置已保存"), r.note)
      onOpenChange(false)
    } catch (e) {
      toast(t("保存失败"), String(e), "error")
    } finally {
      setSaving(false)
    }
  }

  async function showLog() {
    try {
      const l = await api.engineLog()
      setLogText(l.lines.slice(-60).join("\n") || t("（空）"))
    } catch (e) {
      toast(t("读取日志失败"), String(e), "error")
    }
  }

  const field =
    "w-full rounded-lg border border-[#E3E0D9] px-2.5 py-1.5 text-[11px] outline-none focus:border-[#A8A29E] disabled:opacity-50 disabled:bg-[#F5F3EF]"

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg rounded-2xl">
        <DialogTitle className="text-[14px]">{t("设置")}</DialogTitle>
        <p className="mt-1 text-[10.5px] leading-relaxed text-[#8A8781]">{t("写入")}<span className="tabular-nums">{cfg?.config_path ?? "%APPDATA%\\TT_Persona\\config.json"}</span>{t("。环境变量优先级更高；端口改动要重启后端。")}</p>
        {cfg && (
          <div className="mt-3 max-h-[52vh] space-y-2.5 overflow-y-auto pr-1">
            <Row label={t("模型目录 model_dir")} hint={envBlocked("model_dir") ? t("环境变量 {env} 已覆盖，改了不生效", { env: cfg.env_active.model_dir }) : t("本地权重目录；清空则按 model_id 在线下载")}>
              <input
                value={cfg.model_dir}
                disabled={envBlocked("model_dir")}
                onChange={(e) => set("model_dir", e.target.value)}
                className={field}
              />
            </Row>
            <Row label={t("HF 仓库 model_id")} hint={envBlocked("model_id") ? t("环境变量 {env} 已覆盖", { env: cfg.env_active.model_id }) : t("model_dir 为空时使用")}>
              <input
                value={cfg.model_id}
                disabled={envBlocked("model_id")}
                onChange={(e) => set("model_id", e.target.value)}
                className={field}
              />
            </Row>
            <div className="grid grid-cols-3 gap-2">
              <Row label={t("端口")} hint={envBlocked("port") ? t("环境变量已覆盖") : t("重启后端生效")}>
                <input
                  type="number"
                  value={cfg.port}
                  disabled={envBlocked("port")}
                  onChange={(e) => set("port", Number(e.target.value))}
                  className={field}
                />
              </Row>
              <Row label={t("设备")}>
                <select value={cfg.device} onChange={(e) => set("device", e.target.value)} className={field}>
                  <option value="cuda">cuda</option>
                  <option value="cpu">cpu</option>
                </select>
              </Row>
              <Row label={t("精度")}>
                <select value={cfg.dtype} onChange={(e) => set("dtype", e.target.value)} className={field}>
                  <option value="bfloat16">bfloat16</option>
                  <option value="float16">float16</option>
                </select>
              </Row>
            </div>
            <Row label={t("GGUF 模型路径")} hint={t("填了就切到 GGUF 后端（llama.cpp），bf16 引擎不加载；留空 = HF 后端")}>
              <input
                value={cfg.gguf_path}
                onChange={(e) => set("gguf_path", e.target.value)}
                className={field}
                placeholder="D:/AI/LLM/models/xxx-Q4_K_M.gguf"
              />
            </Row>
            {(cfg.gguf_path || "").trim() !== "" && (
              <>
                <Row label={t("llama-server 路径")} hint={t("llama-server.exe 的完整路径，或 PATH 里能找到的名字")}>
                  <input
                    value={cfg.llama_server_bin}
                    onChange={(e) => set("llama_server_bin", e.target.value)}
                    className={field}
                    placeholder="D:/AI/LLM/llama-bXXXX-bin-win-cuda.../llama-server.exe"
                  />
                </Row>
                <div className="grid grid-cols-3 gap-2">
                  <Row label={t("GGUF 端口")} hint={t("重启后端生效")}>
                    <input type="number" value={cfg.gguf_port} onChange={(e) => set("gguf_port", Number(e.target.value))} className={field} />
                  </Row>
                  <Row label={t("GPU 层数 ngl")} hint={t("999 = 全部卸到 GPU")}>
                    <input type="number" value={cfg.gguf_ngl} onChange={(e) => set("gguf_ngl", Number(e.target.value))} className={field} />
                  </Row>
                  <Row label={t("上下文")} hint="llama-server ctx">
                    <input type="number" value={cfg.gguf_ctx} onChange={(e) => set("gguf_ctx", Number(e.target.value))} className={field} />
                  </Row>
                </div>
                <div className="rounded-lg bg-[#FCFBF9] px-2.5 py-2 text-[9.5px] leading-relaxed text-[#B5B0A8]">{t("GGUF 模式只有方向级人格可用（先去人格库点「转 GGUF」）；造向量、试层、神经元扫描要切回 HF 后端。改人格或 α 会懒重启 llama-server。")}</div>
              </>
            )}
            <Row label={t("人格目录 traits_dir")} hint={t("留空 = 仓库 traits/")}>
              <input value={cfg.traits_dir} onChange={(e) => set("traits_dir", e.target.value)} className={field} />
            </Row>
            <label className="flex items-center gap-2 text-[11px] text-[#57534E]">
              <input
                type="checkbox"
                checked={cfg.trust_remote_code}
                onChange={(e) => set("trust_remote_code", e.target.checked)}
                className="h-3 w-3 accent-[#1C1917]"
              />{t("trust_remote_code（只对自 trusting 的模型架构开启）")}</label>
          </div>
        )}

        {logText && (
          <pre className="mt-3 max-h-[180px] overflow-y-auto rounded-lg bg-[#1C1917] px-3 py-2 text-[9.5px] leading-relaxed text-[#D6D2CB]">
            {logText}
          </pre>
        )}

        <div className="mt-4 flex items-center gap-2">
          <button
            onClick={showLog}
            className="rounded-lg border border-[#E3E0D9] px-3 py-1.5 text-[11px] text-[#57534E] hover:border-[#C9C4BA]"
          >{t("查看后端日志")}</button>
          {status?.state === "error" && (
            <button
              onClick={() => {
                onReload()
                onOpenChange(false)
              }}
              className="rounded-lg bg-[#E24B4A] px-3 py-1.5 text-[11px] text-white hover:bg-[#C43D3C]"
            >{t("重试加载")}</button>
          )}
          <div className="ml-auto flex gap-2">
            <button
              onClick={() => onOpenChange(false)}
              className="rounded-lg border border-[#E3E0D9] px-3 py-1.5 text-[11px] text-[#57534E]"
            >{t("取消")}</button>
            <button
              onClick={save}
              disabled={saving || !cfg}
              className="rounded-lg bg-[#1C1917] px-3 py-1.5 text-[11px] text-white disabled:bg-[#D6D2CB]"
            >
              {saving ? t("保存中…") : t("保存")}
            </button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="mb-1 text-[11px] text-[#78716C]">{label}</div>
      {children}
      {hint && <div className="mt-0.5 text-[9.5px] text-[#B5B0A8]">{hint}</div>}
    </label>
  )
}
