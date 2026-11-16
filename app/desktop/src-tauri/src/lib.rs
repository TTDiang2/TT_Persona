//! TT_Persona 桌面外壳。
//!
//! 窗口里装的是 `app/web/dist` 那套页面，接口指向本机 8791。
//! 启动时先探一下端口：后端已经在跑就直接用，没跑就按配置拉起来。
//! 后端输出写进 %APPDATA%/TT_Persona/backend.log（滚动保留），UI 出错时可从
//! `GET /api/engine/log` 读到——之前丢弃 stdout/stderr，加载失败只能盲猜。
//! 托盘常驻：关窗只是隐藏，后端继续服务；托盘菜单可恢复窗口或退出。

use std::fs::OpenOptions;
use std::io::Write;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{Manager, WindowEvent};

const PORT: u16 = 8791;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn appdata_dir() -> PathBuf {
    let base = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(base).join("TT_Persona")
}

fn backend_up() -> bool {
    match format!("127.0.0.1:{PORT}").parse() {
        Ok(addr) => TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok(),
        Err(_) => false,
    }
}

/// %APPDATA%\TT_Persona\backend.json —— 用户可以改这里的 Python 和脚本路径
fn config_path() -> PathBuf {
    appdata_dir().join("backend.json")
}

fn read_backend() -> (String, String) {
    let mut python = String::from(r"D:\AI\LLM\venv\Scripts\python.exe");
    let mut server = String::from(r"D:\TT_Persona\app\server.py");

    let path = config_path();
    match std::fs::read_to_string(&path) {
        Ok(txt) => {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(x) = v.get("python").and_then(|x| x.as_str()) {
                    python = x.to_string();
                }
                if let Some(x) = v.get("server").and_then(|x| x.as_str()) {
                    server = x.to_string();
                }
            }
        }
        Err(_) => {
            // 首次运行：写一份默认配置，方便用户按自己的路径改
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let body = format!(
                "{{\n  \"python\": \"{}\",\n  \"server\": \"{}\"\n}}\n",
                python.replace('\\', "\\\\"),
                server.replace('\\', "\\\\")
            );
            let _ = std::fs::write(&path, body);
        }
    }
    (python, server)
}

/// backend.log 超过 64KB 时只留最后 200 行，防止无限增长
fn rotate_log(path: &std::path::Path) {
    let ok_size = std::fs::metadata(path).map(|m| m.len() < 64 * 1024).unwrap_or(true);
    if ok_size {
        return;
    }
    if let Ok(txt) = std::fs::read_to_string(path) {
        let lines: Vec<&str> = txt.lines().collect();
        let start = lines.len().saturating_sub(200);
        let _ = std::fs::write(path, format!("{}\n", lines[start..].join("\n")));
    }
}

fn spawn_backend() {
    let (python, server) = read_backend();
    let dir = appdata_dir();
    let _ = std::fs::create_dir_all(&dir);
    let log_path = dir.join("backend.log");
    rotate_log(&log_path);
    let mut cmd = Command::new(&python);
    cmd.arg(&server).stdin(Stdio::null());
    match OpenOptions::new().create(true).append(true).open(&log_path) {
        Ok(mut log) => {
            let _ = writeln!(
                log,
                "\n===== {} 拉起后端 =====",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
            );
            match log.try_clone() {
                Ok(log2) => {
                    cmd.stdout(Stdio::from(log)).stderr(Stdio::from(log2));
                }
                Err(_) => {
                    cmd.stdout(Stdio::null()).stderr(Stdio::null());
                }
            }
        }
        Err(_) => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    if let Some(parent) = PathBuf::from(&server).parent() {
        cmd.current_dir(parent);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    match cmd.spawn() {
        Ok(child) => eprintln!("[tt] backend started, pid={}", child.id()),
        Err(e) => eprintln!("[tt] backend failed to start: {e}"),
    }
}

/// 托盘「退出」时把托管的 python 后端一起结束（孤儿会一直占显存）
fn kill_backend() {
    let pid_path = appdata_dir().join("llama-server.pid");
    let pid_file = appdata_dir().join("backend.pid");
    for path in [pid_file, pid_path] {
        let pid = match std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            Some(p) => p,
            None => continue,
        };
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/F", "/PID", &pid.to_string()])
                .creation_flags(CREATE_NO_WINDOW)
                .output();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill").arg(pid.to_string()).output();
        }
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    if backend_up() {
        eprintln!("[tt] backend already listening on {PORT}");
    } else {
        spawn_backend();
    }

    tauri::Builder::default()
        .on_window_event(|window, event| {
            // 关窗 = 隐藏到托盘，后端继续服务；真正退出走托盘菜单
            if let WindowEvent::CloseRequested { api, .. } = event {
                let _ = window.hide();
                api.prevent_close();
            }
        })
        .setup(|app| {
            let show = MenuItem::with_id(app, "show", "显示窗口", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "退出 TT_Persona", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &quit])?;
            TrayIconBuilder::with_id("main")
                .icon(match app.default_window_icon() {
                    Some(icon) => icon.clone(),
                    None => tauri::image::Image::new(&[0, 0, 0, 255], 1, 1)?,
                })
                .tooltip("TT_Persona")
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "quit" => {
                        // 托盘退出也把托管的 python 后端带走，别让它占着 8.5GB 显存
                        kill_backend();
                        app.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
