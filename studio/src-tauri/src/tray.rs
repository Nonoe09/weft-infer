// System tray: the app keeps running (with the local engine) when the window is closed, so
// the same state has to be reachable from the tray menu.

use std::sync::OnceLock;

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Wry};

use crate::commands::AppState;

const TRAY_ID: &str = "weft-tray";
static STATUS_ITEM: OnceLock<MenuItem<Wry>> = OnceLock::new();
static ENGINE_ITEM: OnceLock<MenuItem<Wry>> = OnceLock::new();

pub fn install(app: &AppHandle) -> tauri::Result<()> {
    let show = MenuItem::with_id(app, "show", "Show Weft Studio", true, None::<&str>)?;
    let hide = MenuItem::with_id(app, "hide", "Hide", true, None::<&str>)?;
    let status = MenuItem::with_id(app, "status", status_text(app), false, None::<&str>)?;
    let engine = MenuItem::with_id(app, "engine", engine_label(app), true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(
        app,
        &[
            &show,
            &hide,
            &PredefinedMenuItem::separator(app)?,
            &status,
            &engine,
            &PredefinedMenuItem::separator(app)?,
            &quit,
        ],
    )?;
    let _ = STATUS_ITEM.set(status);
    let _ = ENGINE_ITEM.set(engine);

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .show_menu_on_left_click(false)
        .tooltip("Weft Studio")
        .on_menu_event(on_menu)
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_window(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    builder.build(app)?;
    Ok(())
}

fn on_menu(app: &AppHandle, event: tauri::menu::MenuEvent) {
    match event.id().as_ref() {
        "show" => show_window(app),
        "hide" => {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.hide();
            }
        }
        "engine" => {
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(error) = crate::commands_sidecar::toggle_engine(&app).await {
                    eprintln!("[tray] engine toggle failed: {error}");
                }
                refresh(&app);
            });
        }
        "quit" => app.exit(0),
        _ => {}
    }
}

fn show_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn status_text(app: &AppHandle) -> String {
    let state = app.state::<AppState>();
    let profile = crate::db::profiles::list(&state.db)
        .ok()
        .and_then(|list| list.into_iter().find(|p| p.is_active))
        .map(|p| p.name)
        .unwrap_or_else(|| "no profile".into());
    let side = state.sidecar.status();
    let engine = if side.running {
        format!("Local engine :{}", side.port)
    } else {
        "Local engine stopped".to_string()
    };
    format!("{profile} · {engine}")
}

fn engine_label(app: &AppHandle) -> String {
    if app.state::<AppState>().sidecar.is_running() {
        "Stop Local Engine"
    } else {
        "Start Local Engine"
    }
    .to_string()
}

/// Keep the two dynamic rows honest after a start, a stop or a profile switch.
pub fn refresh(app: &AppHandle) {
    if let Some(item) = STATUS_ITEM.get() {
        let _ = item.set_text(status_text(app));
    }
    if let Some(item) = ENGINE_ITEM.get() {
        let _ = item.set_text(engine_label(app));
    }
}
