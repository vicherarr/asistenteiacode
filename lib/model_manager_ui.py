#!/usr/bin/env python3
"""Interfaz gráfica GTK4 / Libadwaita para gestionar modelos locales y externos de desarrollo-local."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango  # noqa: E402

import model_manager as mm  # noqa: E402


APP_CSS = """
.status-strip {
    background-color: alpha(@window_fg_color, 0.04);
    border-bottom: 1px solid alpha(@window_fg_color, 0.08);
    padding: 8px 16px;
}
.chip {
    border-radius: 999px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
.chip-active {
    background-color: alpha(#2ec27e, 0.22);
    color: #57e389;
}
.chip-project {
    background-color: alpha(#3584e4, 0.18);
    color: #78aeed;
}
.chip-external {
    background-color: alpha(#e5a50a, 0.22);
    color: #f8e45c;
}
.chip-vision {
    background-color: alpha(#9141ac, 0.22);
    color: #dc8add;
}
.chip-gpu {
    background-color: alpha(#26a269, 0.18);
    color: #8ff0a4;
}
.chip-hybrid {
    background-color: alpha(#3584e4, 0.16);
    color: #99c1f1;
}
.chip-nvme {
    background-color: alpha(#ff7800, 0.18);
    color: #ffbe6f;
}
.chip-heavy {
    background-color: alpha(#e01b24, 0.20);
    color: #f66151;
}
.chip-muted {
    background-color: alpha(@window_fg_color, 0.08);
    color: alpha(@window_fg_color, 0.85);
}
.downloads-tray {
    background-color: alpha(@window_fg_color, 0.05);
    border-top: 1px solid alpha(@window_fg_color, 0.10);
    padding: 10px 16px;
}
.mono-small {
    font-family: monospace;
    font-size: 11px;
    opacity: 0.82;
}
"""


def _make_chip(text: str, css_class: str = "chip-muted") -> Gtk.Label:
    lbl = Gtk.Label(label=text)
    lbl.add_css_class("chip")
    lbl.add_css_class(css_class)
    return lbl


def _clear_listbox(lb: Gtk.ListBox) -> None:
    while True:
        row = lb.get_first_child()
        if row is None:
            break
        lb.remove(row)


def _clear_box(box: Gtk.Box) -> None:
    while True:
        child = box.get_first_child()
        if child is None:
            break
        box.remove(child)


def _fit_css_class(fit_level: str) -> str:
    return {
        "gpu": "chip-gpu",
        "hybrid": "chip-hybrid",
        "nvme": "chip-nvme",
        "heavy": "chip-heavy",
    }.get(fit_level, "chip-muted")


def _fmt_eta(eta_s: float | None) -> str:
    if eta_s is None or eta_s < 0:
        return "--"
    sec = int(eta_s)
    if sec >= 3600:
        return f"{sec // 3600}h {(sec % 3600) // 60}m"
    if sec >= 60:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec}s"


HF_FIT_FILTER_KEYS = ["all", "runnable", "gpu", "ram", "nvme", "heavy", "fits_disk"]
HF_FIT_FILTER_LABELS = [
    "Todos los tamaños",
    "Se pueden ejecutar aquí ✓",
    "100% en GPU ⚡ (cabe en VRAM)",
    "Cabe en GPU + RAM",
    "Cabe en NVMe (≤60 GiB)",
    "Solo NVMe pesado ⚠️",
    "Cabe en mi disco libre",
]

HF_ENGINE_FILTER_KEYS = ["all", "bmoe", "llama", "tabby", "litert"]
HF_ENGINE_FILTER_LABELS = ["Cualquier motor", "BigMoeOnEdge", "llama.cpp", "TabbyAPI", "LiteRT-LM"]
ENGINE_DISPLAY_NAMES = {
    "bmoe": "BMOE",
    "llama": "llama.cpp",
    "tabby": "TabbyAPI",
    "strata": "Strata",
    "litert": "LiteRT",
}
ENGINE_DESCRIPTIONS = {
    "bmoe": "BigMoeOnEdge: CUDA + NVMe con expert caching; ideal para MoE que no caben en VRAM.",
    "llama": "llama.cpp: reparte capas entre GPU y CPU/RAM; 100% GPU si el modelo cabe en VRAM.",
    "tabby": "TabbyAPI / ExLlamaV3: modelos EXL3/EXL2 con caché KV en VRAM o NVMe.",
    "strata": "Strata: ejecución MoE acelerada con expert caching en GPU + RAM + NVMe.",
    "litert": "LiteRT-LM: modelos .litertlm en GPU o CPU.",
}


def _fit_matches_filter(
    fit_level: str,
    filter_key: str,
    size_bytes: int,
    disk_free_bytes: int,
    *,
    verified: bool = False,
    engines: list[str] | None = None,
) -> bool:
    if filter_key == "all":
        return True
    if filter_key == "runnable":
        if verified:
            if engines is not None and not engines:
                return False
            return size_bytes <= 0 or disk_free_bytes <= 0 or size_bytes <= disk_free_bytes
        return False
    if filter_key == "gpu":
        return fit_level == "gpu"
    if filter_key == "ram":
        return fit_level in ("gpu", "hybrid")
    if filter_key == "nvme":
        return fit_level in ("gpu", "hybrid", "nvme")
    if filter_key == "heavy":
        return fit_level == "heavy"
    if filter_key == "fits_disk":
        return size_bytes <= 0 or disk_free_bytes <= 0 or size_bytes <= disk_free_bytes
    return True


def _recommended_variant_index(variants: list[mm.HFDownloadVariant]) -> int:
    for pref in ("q4_k_m", "q4_k_p", "q4_k_s", "iq4_xs", "q4_0", "q4_k", "q3_k_m", "q2_k"):
        for idx, v in enumerate(variants):
            if pref in v.label.lower():
                return idx
    return min(range(len(variants)), key=lambda i: variants[i].total_bytes) if variants else 0


def _pick_recommended_variant(variants: list[mm.HFDownloadVariant]) -> mm.HFDownloadVariant | None:
    if not variants:
        return None
    return variants[_recommended_variant_index(variants)]


class UseModelDialog(Adw.Dialog):
    """Diálogo para configurar motor/contexto/visión y arrancar cualquier modelo."""

    def __init__(
        self,
        parent_win: "ModelManagerWindow",
        *,
        title: str,
        target: str,
        default_backend: str,
        has_vision: bool = False,
        default_ctx: int = 65536,
        presets: list[str] | None = None,
        extra_dirs: list[Path] | None = None,
        external_model: mm.LocalModel | None = None,
        allowed_engines: list[str] | None = None,
        model_path: Path | None = None,
        model_size_bytes: int = 0,
    ) -> None:
        super().__init__(title=f"Usar modelo · {title}", content_width=540, content_height=560)
        self.parent_win = parent_win
        self.target = target
        self.extra_dirs = extra_dirs or []
        self.external_model = external_model
        self.presets = presets or []
        self.model_path = model_path
        self.project_dir: str | None = None
        self.default_ctx = default_ctx
        self.model_size_bytes = model_size_bytes
        self.preset_metas: dict[str, dict[str, Any]] = {
            str(p.get("key")): p
            for p in getattr(parent_win, "presets", [])
            if isinstance(p, dict) and p.get("key")
        }

        tv = Adw.ToolbarView()
        hb = Adw.HeaderBar()
        tv.add_top_bar(hb)

        scroll = Gtk.ScrolledWindow(vexpand=True)
        self.scroll = scroll
        clamp = Adw.Clamp(maximum_size=520, margin_top=16, margin_bottom=16, margin_start=16, margin_end=16)
        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)

        # Aviso si ya hay un modelo cargado en :5050 (se detendrá automáticamente antes de cargar este)
        self.warn_banner: Adw.Banner | None = None
        st = parent_win.sys_status or {}
        if st.get("running"):
            active_name = str(st.get("running_model") or st.get("active_model") or "")
            if active_name and active_name not in (target, title):
                wtext = (
                    f"Ya hay otro modelo cargado en :{st.get('port', 5050)} («{active_name}»). "
                    "Se detendrá automáticamente antes de cargar este."
                )
            elif active_name:
                wtext = f"«{active_name}» ya está activo en :{st.get('port', 5050)}; se reiniciará con esta configuración."
            else:
                wtext = (
                    f"El puerto :{st.get('port', 5050)} está en uso; "
                    "se detendrá el modelo actual antes de cargar este."
                )
            self.warn_banner = Adw.Banner(title=wtext)
            self.warn_banner.set_revealed(True)
            root_box.append(self.warn_banner)

        grp = Adw.PreferencesGroup(title="Configuración de ejecución", description=target)

        # Selector de preset directo si aplica
        self.preset_combo: Adw.ComboRow | None = None
        if self.presets:
            self.preset_combo = Adw.ComboRow(title="Preset preconfigurado", subtitle="Opcional: aplica los parámetros recomendados")
            model_list = Gtk.StringList.new(["Personalizado"] + self.presets)
            self.preset_combo.set_model(model_list)
            self.preset_combo.set_selected(1)
            grp.add(self.preset_combo)

        # Motor (solo los compatibles con este modelo/archivo)
        all_engine_labels = {
            "bmoe": "BigMoeOnEdge (CUDA + NVMe)",
            "llama": "llama.cpp (GPU + CPU)",
            "tabby": "TabbyAPI (EXL3 / EXL2)",
            "strata": "Strata",
            "litert": "LiteRT-LM",
        }
        if allowed_engines:
            self.engines = [e for e in allowed_engines if e in all_engine_labels]
        else:
            self.engines = [default_backend] if default_backend in all_engine_labels else []
        if not self.engines and default_backend in all_engine_labels:
            self.engines = [default_backend]
        initial_preset_key = self.presets[0] if self.presets else ""
        initial_preset_meta = self.preset_metas.get(initial_preset_key)
        initial_guess = mm.recommended_runtime_defaults(
            st,
            backend=default_backend,
            model_bytes=self.model_size_bytes,
            engines=self.engines,
            preset=initial_preset_meta,
            fallback_ctx=default_ctx,
        )
        initial_engine = str(initial_guess.get("engine") or default_backend)
        initial_defaults = mm.recommended_runtime_defaults(
            st,
            backend=initial_engine,
            model_bytes=self.model_size_bytes,
            engines=self.engines,
            preset=initial_preset_meta
            if (initial_preset_meta and initial_preset_meta.get("backend") == initial_engine)
            else None,
            force_engine=True,
            fallback_ctx=default_ctx,
        )
        eng_labels = [all_engine_labels[e] for e in self.engines]
        self.engine_combo = Adw.ComboRow(title="Motor")
        self.engine_combo.set_model(Gtk.StringList.new(eng_labels or ["Sin motor compatible"]))
        idx_eng = self.engines.index(initial_engine) if initial_engine in self.engines else 0
        self.engine_combo.set_selected(idx_eng)
        grp.add(self.engine_combo)
        self.engine_help_lbl = Gtk.Label(label="", xalign=0, wrap=True)
        self.engine_help_lbl.add_css_class("dim-label")
        grp.add(self.engine_help_lbl)

        # Contexto (por defecto el recomendado para el hardware y, si existe, el preset calibrado)
        self.ctxs = [32768, 65536, 131072, 262144, 16384, 8192]
        ctx_labels = ["32K (32768)", "64K (65536)", "128K (131072)", "256K (262144)", "16K (16384)", "8K (8192)"]
        self.ctx_combo = Adw.ComboRow(title="Ventana de contexto")
        self.ctx_combo.set_model(Gtk.StringList.new(ctx_labels))
        initial_ctx = int(initial_defaults.get("ctx") or default_ctx)
        if initial_ctx in self.ctxs:
            idx_ctx = self.ctxs.index(initial_ctx)
        elif default_ctx in self.ctxs:
            idx_ctx = self.ctxs.index(default_ctx)
        else:
            idx_ctx = 1
        self.ctx_combo.set_selected(idx_ctx)
        grp.add(self.ctx_combo)

        # Caché KV
        self.caches = ["k8v4", "q8_0", "q4_0", "6,4", "Q4", "Q8", "int8", "fp8", "none"]
        self.cache_combo = Adw.ComboRow(title="Caché KV")
        self.cache_combo.set_model(Gtk.StringList.new(self.caches))
        initial_cache = str(initial_defaults.get("cache") or "")
        if initial_cache not in self.caches:
            initial_cache = {
                "bmoe": "k8v4",
                "llama": "q8_0",
                "tabby": "6,4",
                "strata": "int8",
                "litert": "none",
            }.get(initial_engine, "k8v4")
        self.cache_combo.set_selected(self.caches.index(initial_cache))
        grp.add(self.cache_combo)

        # Effort
        self.efforts = ["low", "off", "high", "xhigh"]
        self.effort_combo = Adw.ComboRow(title="Esfuerzo de razonamiento")
        self.effort_combo.set_model(Gtk.StringList.new(["low (recomendado)", "off (sin thinking)", "high", "xhigh"]))
        def_eff = parent_win.cfg.default_effort
        self.effort_combo.set_selected(self.efforts.index(def_eff) if def_eff in self.efforts else 0)
        grp.add(self.effort_combo)

        # Visión
        self.vision_switch = Adw.SwitchRow(
            title="Activar visión local (mmproj / VLM)",
            subtitle="Solo si el modelo soporta proyector de imagen; desactivarlo ahorra VRAM",
        )
        self.vision_switch.set_active(False)
        self.vision_switch.set_sensitive(
            has_vision or any(e in ("bmoe", "tabby", "strata") for e in self.engines)
        )
        grp.add(self.vision_switch)

        # Sincronización DSH / OpenCode y selectores de integración
        grp_sync = Adw.PreferencesGroup(
            title="Integración con clientes",
            description="Se aplica al lanzar DeepSeek Harness u OpenCode tras cargar el modelo",
        )
        self.dsh_profile_keys = ["web", "android-studio", "game-studio", "cad-studio"]
        self.dsh_profile_labels = ["Web (navegador)", "Android Studio", "Game Studio", "CAD Studio"]
        self.dsh_profile_combo = Adw.ComboRow(title="Perfil de DeepSeek Harness")
        self.dsh_profile_combo.set_model(Gtk.StringList.new(self.dsh_profile_labels))
        self.dsh_profile_combo.set_selected(0)
        grp_sync.add(self.dsh_profile_combo)

        self.oc_modes = ["mini", "desktop"]
        self.oc_mode_combo = Adw.ComboRow(title="Modo de OpenCode")
        self.oc_mode_combo.set_model(Gtk.StringList.new(["Terminal Mini", "OpenCode Desktop"]))
        self.oc_mode_combo.set_selected(0)
        grp_sync.add(self.oc_mode_combo)

        self.project_row = Adw.ActionRow(
            title="Carpeta de proyecto (opcional)",
            subtitle="Sin seleccionar (se abrirá en la carpeta personal)",
        )
        btn_pick_project = Gtk.Button(label="Elegir…", valign=Gtk.Align.CENTER)
        btn_pick_project.add_css_class("flat")
        btn_pick_project.connect("clicked", lambda *_: self._pick_project_folder())
        btn_clear_project = Gtk.Button(label="Quitar", valign=Gtk.Align.CENTER, visible=False)
        btn_clear_project.add_css_class("flat")
        btn_clear_project.connect("clicked", lambda *_: self._clear_project_folder())
        self.project_clear_btn = btn_clear_project
        self.project_row.add_suffix(btn_pick_project)
        self.project_row.add_suffix(btn_clear_project)
        grp_sync.add(self.project_row)

        self.dsh_switch = Adw.SwitchRow(title="Sincronizar con DeepSeek Harness (~/.dsh)")
        self.dsh_switch.set_active(True)
        self.oc_switch = Adw.SwitchRow(title="Sincronizar con OpenCode")
        self.oc_switch.set_active(True)
        grp_sync.add(self.dsh_switch)
        grp_sync.add(self.oc_switch)

        root_box.append(grp)
        root_box.append(grp_sync)

        # Barra de estado al arrancar
        self.status_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, visible=False)
        self.spinner = Gtk.Spinner()
        self.status_label = Gtk.Label(label="Arrancando servidor...", hexpand=True, xalign=0, wrap=True)
        self.status_box.append(self.spinner)
        self.status_box.append(self.status_label)
        root_box.append(self.status_box)

        # Botones de acción tras cargar el modelo
        btn_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.btn_start_only = Gtk.Button(label="Solo servidor :5050")
        self.btn_start_only.add_css_class("suggested-action")
        self.btn_start_only.add_css_class("pill")
        self.btn_start_only.connect("clicked", lambda *_: self._launch(action="server"))

        self.btn_test = Gtk.Button(label="Cargar + Probar aquí")
        self.btn_test.add_css_class("pill")
        self.btn_test.connect("clicked", lambda *_: self._launch(action="test"))

        self.btn_dsh = Gtk.Button(label="Cargar + DeepSeek Harness")
        self.btn_dsh.add_css_class("pill")
        self.btn_dsh.connect("clicked", lambda *_: self._launch(action="dsh"))

        self.btn_oc = Gtk.Button(label="Cargar + OpenCode")
        self.btn_oc.add_css_class("pill")
        self.btn_oc.connect("clicked", lambda *_: self._launch(action="opencode"))

        btn_box.append(self.btn_start_only)
        btn_box.append(self.btn_test)
        btn_box.append(self.btn_dsh)
        btn_box.append(self.btn_oc)
        root_box.append(btn_box)

        self.engine_combo.connect("notify::selected", self._on_engine_changed)
        if self.preset_combo is not None:
            self.preset_combo.connect("notify::selected", self._on_preset_changed)
        self._on_engine_changed()

        clamp.set_child(root_box)
        scroll.set_child(clamp)
        tv.set_content(scroll)
        self.set_child(tv)
        GLib.idle_add(self._scroll_to_top)
        self.connect("map", lambda *_: GLib.idle_add(self._scroll_to_top))

    def _scroll_to_top(self) -> bool:
        try:
            adj = self.scroll.get_vadjustment()
            if adj is not None:
                adj.set_value(0)
        except Exception:
            pass
        return False

    def _current_preset_meta(self) -> dict[str, Any] | None:
        if self.preset_combo is None:
            return None
        sel = self.preset_combo.get_selected()
        if sel <= 0 or sel - 1 >= len(self.presets):
            return None
        return self.preset_metas.get(self.presets[sel - 1])

    def _on_preset_changed(self, *_args: Any) -> None:
        meta = self._current_preset_meta()
        if meta and meta.get("backend") in self.engines:
            idx = self.engines.index(str(meta["backend"]))
            if self.engine_combo.get_selected() != idx:
                self.engine_combo.set_selected(idx)
                return
        self._on_engine_changed()

    def _on_engine_changed(self, *_args: Any) -> None:
        if not self.engines:
            self.engine_help_lbl.set_text("No hay ningún motor compatible detectado para este modelo.")
            return
        idx = self.engine_combo.get_selected()
        eng = self.engines[idx] if 0 <= idx < len(self.engines) else self.engines[0]
        meta = self._current_preset_meta()
        use_meta = meta if (meta and meta.get("backend") == eng) else None
        defaults = mm.recommended_runtime_defaults(
            self.parent_win.sys_status,
            backend=eng,
            model_bytes=self.model_size_bytes,
            engines=self.engines,
            preset=use_meta,
            force_engine=True,
            fallback_ctx=self.default_ctx,
        )
        rec_ctx = int(defaults.get("ctx") or self.default_ctx)
        if rec_ctx in self.ctxs:
            self.ctx_combo.set_selected(self.ctxs.index(rec_ctx))
        rec_cache = str(defaults.get("cache") or "")
        if rec_cache in self.caches:
            self.cache_combo.set_selected(self.caches.index(rec_cache))

        engines_note = " / ".join(ENGINE_DISPLAY_NAMES.get(e, e) for e in self.engines)
        fit_txt = str(defaults.get("fit_label") or "Tamaño n/d")
        fit_hint = str(defaults.get("fit_hint") or "")
        extra = f" — {fit_hint}" if fit_hint and fit_hint != fit_txt else ""
        preset_note = " (preset calibrado)" if use_meta else ""
        self.engine_help_lbl.set_text(
            f"{ENGINE_DESCRIPTIONS.get(eng, '')} Motores compatibles: {engines_note}. "
            f"Recomendado para este equipo: motor {ENGINE_DISPLAY_NAMES.get(eng, eng)}, "
            f"{rec_ctx // 1024}K, KV {rec_cache} ({fit_txt}){extra}{preset_note}."
        )

    def _pick_project_folder(self) -> None:
        fd = Gtk.FileDialog(title="Seleccionar carpeta de proyecto")
        # Gtk.FileDialog necesita una Gtk.Window como padre; Adw.Dialog no lo es.
        parent = self.parent_win if isinstance(self.parent_win, Gtk.Window) else self.get_root()
        try:
            fd.select_folder(parent, None, self._on_project_folder_picked)
        except Exception as exc:
            self.parent_win.show_toast(f"No se pudo abrir el selector de carpeta: {exc}")

    def _on_project_folder_picked(self, fd: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            folder = fd.select_folder_finish(res)
        except GLib.Error:
            return
        except Exception as exc:
            self.parent_win.show_toast(f"No se pudo elegir la carpeta: {exc}")
            return
        if folder and folder.get_path():
            self.project_dir = folder.get_path()
            self.project_row.set_subtitle(self.project_dir)
            self.project_clear_btn.set_visible(True)

    def _clear_project_folder(self) -> None:
        self.project_dir = None
        self.project_row.set_subtitle("Sin seleccionar (se abrirá en la carpeta personal)")
        self.project_clear_btn.set_visible(False)

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        for b in (self.btn_start_only, self.btn_test, self.btn_dsh, self.btn_oc):
            b.set_sensitive(not busy)
        self.status_box.set_visible(busy)
        if busy:
            self.spinner.start()
            self.status_label.set_label(msg)
        else:
            self.spinner.stop()

    def _launch(self, action: str = "server") -> None:
        if getattr(self.parent_win, "_starting_model", False):
            self.parent_win.show_toast("Ya hay un arranque de modelo en curso; espera a que termine.")
            return
        if not self.engines:
            self.parent_win.show_toast("No hay ningún motor compatible con este modelo.")
            return
        backend = self.engines[self.engine_combo.get_selected()]
        ctx = self.ctxs[self.ctx_combo.get_selected()]
        cache = self.caches[self.cache_combo.get_selected()]
        effort = self.efforts[self.effort_combo.get_selected()]
        vision = self.vision_switch.get_active()
        sync_dsh = self.dsh_switch.get_active() or (action == "dsh")
        sync_oc = self.oc_switch.get_active() or (action == "opencode")

        chosen_target = self.target
        if self.preset_combo is not None and self.preset_combo.get_selected() > 0:
            preset_key = self.presets[self.preset_combo.get_selected() - 1]
            chosen_target = preset_key
            preset_backend = next(
                (str(p.get("backend") or "") for p in self.parent_win.presets if p.get("key") == preset_key),
                "",
            )
            # Si el preset es de otro motor (p. ej. BMOE) pero el usuario elige llama.cpp, usar la ruta del GGUF.
            if self.model_path is not None and preset_backend and preset_backend != backend:
                chosen_target = str(self.model_path)

        self._set_busy(True, f"Iniciando {chosen_target} con {backend} ({ctx // 1024}K)...")
        self.parent_win._starting_model = True

        def worker() -> None:
            # Si es una carpeta Tabby externa fuera de TABBY_DIR/models, enlazarla antes sin duplicar
            if self.external_model and backend == "tabby" and self.external_model.primary_path.parent != self.parent_win.cfg.tabby_models_dir:
                try:
                    mm.link_external_model_to_project(self.parent_win.cfg, self.external_model, "tabby")
                except Exception as exc:
                    GLib.idle_add(self._on_finished, False, f"Error enlazando EXL3 en TabbyAPI: {exc}", action)
                    return

            try:
                ok, out = mm.start_model_sync(
                    self.parent_win.cfg,
                    model_target=chosen_target,
                    backend=backend,
                    ctx=ctx,
                    cache=cache,
                    effort=effort,
                    vision=vision,
                    sync_dsh=sync_dsh,
                    sync_opencode=sync_oc,
                    extra_dirs=self.extra_dirs,
                )
            except Exception as exc:
                ok, out = False, str(exc)
            GLib.idle_add(self._on_finished, ok, out, action)

        threading.Thread(target=worker, daemon=True).start()

    def _on_finished(self, ok: bool, out: str, action: str = "server") -> None:
        self._set_busy(False)
        self.parent_win._starting_model = False
        self.parent_win.refresh_all()
        if not ok:
            err_dlg = Adw.AlertDialog(heading="Error al arrancar el modelo", body=out[-1500:] if out else "Fallo desconocido.")
            err_dlg.add_response("ok", "Cerrar")
            err_dlg.present(self.parent_win)
            return

        profile = self.dsh_profile_keys[self.dsh_profile_combo.get_selected()]
        oc_mode = self.oc_modes[self.oc_mode_combo.get_selected()]

        if action == "test":
            self.parent_win.view_stack.set_visible_child_name("test")
            self.parent_win.show_toast("Modelo cargado. Listo para probar en «Probar modelo».")
        elif action == "dsh":
            c_ok, c_msg = mm.launch_dsh_profile(
                self.parent_win.cfg,
                profile=profile,
                project_dir=self.project_dir,
            )
            self.parent_win.show_toast(c_msg if c_ok else f"Servidor listo, pero: {c_msg}")
        elif action == "opencode":
            c_ok, c_msg = mm.launch_opencode_client(
                self.parent_win.cfg,
                mode=oc_mode,
                project_dir=self.project_dir,
            )
            self.parent_win.show_toast(c_msg if c_ok else f"Servidor listo, pero: {c_msg}")
        else:
            self.parent_win.show_toast("Servidor listo en http://127.0.0.1:5050/v1")
        self.close()


class HFRepoDialog(Adw.Dialog):
    """Diálogo para inspeccionar archivos/cuantizaciones de un repo de Hugging Face y descargarlo."""

    def __init__(
        self,
        parent_win: "ModelManagerWindow",
        repo_id: str,
        summary: mm.HFRepoSummary | None = None,
    ) -> None:
        super().__init__(title=repo_id, content_width=700, content_height=680)
        self.parent_win = parent_win
        self.repo_id = repo_id
        self.summary = summary
        self.variants: list[mm.HFDownloadVariant] = []
        self.selected_idx: int = 0
        self.check_buttons: list[Gtk.CheckButton] = []

        tv = Adw.ToolbarView()
        hb = Adw.HeaderBar()
        tv.add_top_bar(hb)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin_top=12, margin_bottom=12, margin_start=16, margin_end=16)

        self.loading_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10, halign=Gtk.Align.CENTER, margin_top=24)
        self.spinner = Gtk.Spinner()
        self.spinner.start()
        self.loading_box.append(self.spinner)
        self.loading_box.append(Gtk.Label(label=f"Consultando archivos y cuantizaciones de {repo_id}..."))
        box.append(self.loading_box)

        self.content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, visible=False, vexpand=True)

        self.summary_lbl = Gtk.Label(label="", xalign=0, wrap=True)
        self.summary_lbl.add_css_class("dim-label")
        self.content_box.append(self.summary_lbl)

        # Destino / opciones
        opts_grp = Adw.PreferencesGroup(
            title="Opciones de descarga",
            description="El motor se elige entre los compatibles con la variante seleccionada",
        )
        self.dest_combo = Adw.ComboRow(title="Motor / carpeta destino")
        self.dest_backends: list[str] = []
        cfg = self.parent_win.cfg
        self.dest_engine_labels = {
            "bmoe": f"BigMoeOnEdge ({cfg.bmoe_models_dir})",
            "llama": f"llama.cpp ({cfg.llama_models_dir})",
            "tabby": f"TabbyAPI ({cfg.tabby_models_dir})",
            "litert": f"LiteRT ({cfg.litert_models_dir})",
        }
        self.dest_combo.set_model(Gtk.StringList.new([self.dest_engine_labels["bmoe"]]))
        self.dest_combo.connect("notify::selected", lambda *_: self._on_dest_engine_changed())
        opts_grp.add(self.dest_combo)
        self.engine_note_lbl = Gtk.Label(label="", xalign=0, wrap=True)
        self.engine_note_lbl.add_css_class("dim-label")
        opts_grp.add(self.engine_note_lbl)

        self.mmproj_switch = Adw.SwitchRow(
            title="Descargar proyector de visión (mmproj)",
            subtitle="Incluye soporte multimodal si el repositorio trae archivo mmproj",
        )
        self.mmproj_switch.set_active(True)
        opts_grp.add(self.mmproj_switch)
        self.content_box.append(opts_grp)

        fit_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        lbl_fit = Gtk.Label(label="Filtrar variantes por encaje en este equipo:")
        lbl_fit.add_css_class("dim-label")
        self.fit_filter = Gtk.DropDown.new_from_strings(HF_FIT_FILTER_LABELS)
        self.fit_filter.connect("notify::selected", lambda *_: self._render_variants())
        fit_bar.append(lbl_fit)
        fit_bar.append(self.fit_filter)
        self.content_box.append(fit_bar)

        lbl_var = Gtk.Label(label="Cuantizaciones / variantes disponibles:", xalign=0)
        lbl_var.add_css_class("heading")
        self.content_box.append(lbl_var)

        scroll = Gtk.ScrolledWindow(vexpand=True)
        self.var_list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.var_list.add_css_class("boxed-list")
        scroll.set_child(self.var_list)
        self.content_box.append(scroll)

        self.btn_dl = Gtk.Button(label="Descargar variante seleccionada")
        self.btn_dl.add_css_class("suggested-action")
        self.btn_dl.add_css_class("pill")
        self.btn_dl.connect("clicked", self._on_download)
        self.content_box.append(self.btn_dl)

        box.append(self.content_box)

        self.error_lbl = Gtk.Label(label="", visible=False, wrap=True)
        box.append(self.error_lbl)

        tv.set_content(box)
        self.set_child(tv)
        self._fetch_variants()

    def _fetch_variants(self) -> None:
        def worker() -> None:
            try:
                variants = mm.inspect_hf_repo(
                    self.parent_win.cfg,
                    self.repo_id,
                    system_status=self.parent_win.sys_status,
                )
                GLib.idle_add(self._populate, variants, "")
            except Exception as exc:
                GLib.idle_add(self._populate, [], str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _populate(self, variants: list[mm.HFDownloadVariant], err: str) -> None:
        self.spinner.stop()
        self.loading_box.set_visible(False)
        if err:
            self.error_lbl.set_label(f"Error consultando Hugging Face: {err}")
            self.error_lbl.set_visible(True)
            return
        if not variants:
            self.error_lbl.set_label("Este repositorio no contiene archivos .gguf, .litertlm ni pesos .safetensors compatibles.")
            self.error_lbl.set_visible(True)
            return

        self.variants = variants
        self.content_box.set_visible(True)
        has_mm = any(v.mmproj_files for v in variants)
        self.mmproj_switch.set_visible(has_mm)

        rec_idx = _recommended_variant_index(variants)
        self.selected_idx = rec_idx
        self._update_summary()
        self._render_variants()

    def _update_summary(self) -> None:
        variants = self.variants
        st = self.parent_win.sys_status or {}
        vram = int(st.get("vram_total_mb") or 0)
        ram = int(st.get("ram_total_mb") or 0)
        disk_free = int(st.get("disk_free_bytes") or 0)
        lines = [
            f"Este equipo: VRAM {vram or '?'} MiB · RAM {(ram / 1024 if ram else 0):.1f} GiB · "
            f"disco libre {mm.format_bytes(disk_free)}"
        ]
        sized = [v for v in variants if v.total_bytes > 0]
        if sized:
            best = min(sized, key=lambda v: v.total_bytes)
            rec = _pick_recommended_variant(sized) or best
            engines_txt = " / ".join(ENGINE_DISPLAY_NAMES.get(e, e) for e in best.engines) or "ninguno"
            lines.append(
                f"{len(variants)} variante(s) · Más pequeña: {best.label} ({mm.format_bytes(best.total_bytes)}) → "
                f"{best.fit_label} — {best.fit_hint} · motores: {engines_txt}"
            )
            if rec is not best:
                rec_engines = " / ".join(ENGINE_DISPLAY_NAMES.get(e, e) for e in rec.engines) or "ninguno"
                lines.append(
                    f"Recomendada: {rec.label} ({mm.format_bytes(rec.total_bytes)}) → "
                    f"{rec.fit_label} — {rec.fit_hint} · motores: {rec_engines}"
                )
            if best.verification_note:
                lines.append(f"Formato: {'✓ ' if best.format_verified else '⚠ '}{best.verification_note}")
            if disk_free > 0 and best.total_bytes > disk_free:
                lines.append(
                    f"⚠ La variante más pequeña ({mm.format_bytes(best.total_bytes)}) no cabe en el disco libre "
                    f"({mm.format_bytes(disk_free)})."
                )
        elif self.summary and self.summary.fit_hint:
            lines.append(self.summary.fit_hint)
        extra: list[str] = []
        if self.summary is not None:
            if self.summary.verification_note:
                extra.append(f"Verificación: {self.summary.verification_note}")
            if self.summary.gated:
                extra.append("Repo gated (requiere aceptar términos/token)")
            if self.summary.license:
                extra.append(f"Licencia: {self.summary.license}")
        if extra:
            lines.append(" · ".join(extra))
        self.summary_lbl.set_text("\n".join(lines))

    def _render_variants(self) -> None:
        _clear_listbox(self.var_list)
        self.check_buttons = []
        fkey = HF_FIT_FILTER_KEYS[self.fit_filter.get_selected()]
        disk_free = int((self.parent_win.sys_status or {}).get("disk_free_bytes") or 0)
        visible_indices = [
            idx
            for idx, v in enumerate(self.variants)
            if _fit_matches_filter(
                v.fit_level,
                fkey,
                v.total_bytes,
                disk_free,
                verified=v.format_verified,
                engines=v.engines,
            )
        ]
        if self.selected_idx not in visible_indices and visible_indices:
            self.selected_idx = visible_indices[0]

        rec_idx = _recommended_variant_index(self.variants)
        anchor_cb: Gtk.CheckButton | None = None
        for idx in visible_indices:
            v = self.variants[idx]
            engines_txt = " / ".join(ENGINE_DISPLAY_NAMES.get(e, e) for e in v.engines) or "ninguno"
            subtitle = f"{mm.format_bytes(v.total_bytes)} · {v.fit_hint} · motores: {engines_txt}"
            if v.verification_note:
                subtitle += f" · {'✓' if v.format_verified else '⚠'} {v.verification_note}"
            disk_warn = v.total_bytes > 0 and disk_free > 0 and v.total_bytes > disk_free
            if disk_warn:
                subtitle += f" · ⚠ No cabe en disco libre ({mm.format_bytes(disk_free)})"
            row = Adw.ActionRow(
                title=GLib.markup_escape_text(v.label),
                subtitle=GLib.markup_escape_text(subtitle),
            )
            cb = Gtk.CheckButton()
            if anchor_cb is None:
                anchor_cb = cb
            else:
                cb.set_group(anchor_cb)
            cb.set_active(idx == self.selected_idx)
            cb.connect("toggled", self._on_radio_toggled, idx)
            row.add_prefix(cb)
            row.set_activatable_widget(cb)
            if idx == rec_idx:
                row.add_suffix(_make_chip("Recomendada", "chip-project"))
            if v.fit_label:
                row.add_suffix(_make_chip(v.fit_label, _fit_css_class(v.fit_level)))
            row.add_suffix(
                _make_chip(
                    "Verificado ✓" if v.format_verified else "Formato ⚠",
                    "chip-active" if v.format_verified else "chip-external",
                )
            )
            self.var_list.append(row)
            self.check_buttons.append(cb)
        if not visible_indices:
            self.var_list.append(
                Adw.ActionRow(title="Ninguna variante cumple el filtro seleccionado")
            )
        self.btn_dl.set_sensitive(bool(visible_indices))
        self._update_dest_options()

    def _update_dest_options(self) -> None:
        if not self.variants:
            return
        v = self.variants[self.selected_idx]
        engines = list(v.engines) or [v.backend_hint]
        prev = ""
        if 0 <= self.dest_combo.get_selected() < len(self.dest_backends):
            prev = self.dest_backends[self.dest_combo.get_selected()]
        if prev not in engines:
            prev = mm.recommended_engine_for_fit(v.fit_level, engines, v.backend_hint) or (
                v.backend_hint if v.backend_hint in engines else engines[0]
            )
        self.dest_backends = engines
        self.dest_combo.set_model(
            Gtk.StringList.new([self.dest_engine_labels.get(e, e) for e in engines])
        )
        self.dest_combo.set_selected(engines.index(prev))
        self._on_dest_engine_changed()

    def _on_dest_engine_changed(self) -> None:
        if not self.dest_backends:
            self.engine_note_lbl.set_text("")
            return
        idx = self.dest_combo.get_selected()
        eng = self.dest_backends[idx] if 0 <= idx < len(self.dest_backends) else self.dest_backends[0]
        self.engine_note_lbl.set_text(ENGINE_DESCRIPTIONS.get(eng, ""))

    def _on_radio_toggled(self, btn: Gtk.CheckButton, idx: int) -> None:
        if btn.get_active():
            self.selected_idx = idx
            self._update_dest_options()

    def _on_download(self, *_args: Any) -> None:
        if not self.variants or not self.dest_backends:
            return
        v = self.variants[self.selected_idx]
        sel = self.dest_combo.get_selected()
        if sel < 0 or sel >= len(self.dest_backends):
            return
        target_be = self.dest_backends[sel]
        include_mm = self.mmproj_switch.get_visible() and self.mmproj_switch.get_active()
        try:
            specs = mm.build_hf_download_specs(
                self.parent_win.cfg,
                self.repo_id,
                v,
                target_backend=target_be,
                include_mmproj=include_mm,
            )
        except Exception as exc:
            self.parent_win.show_toast(f"No se puede descargar para {target_be}: {exc}")
            return
        self.parent_win.dl_manager.start_download(f"{self.repo_id} · {v.label}", target_be, specs)
        self.parent_win.show_toast(
            f"Descarga iniciada: {v.label} → {ENGINE_DISPLAY_NAMES.get(target_be, target_be)}"
        )
        self.close()


class ModelManagerWindow(Adw.ApplicationWindow):
    """Ventana principal GTK4 + Libadwaita del Gestor de Modelos IA."""

    def __init__(self, app: Adw.Application) -> None:
        super().__init__(application=app, title="Gestor de Modelos IA · desarrollo-local", default_width=1140, default_height=760)
        self.set_size_request(780, 560)
        self.cfg = mm.load_config()
        self.presets = mm.load_presets_from_shell(self.cfg)
        self._startup_cleanup_removed = 0
        self._startup_cleanup_freed = 0
        # Al arrancar, eliminar .part huérfanos de descargas canceladas/interrumpidas en directorios gestionados.
        try:
            freed, removed = mm.cleanup_partial_downloads(self.cfg, include_external=False)
            self._startup_cleanup_removed = len(removed)
            self._startup_cleanup_freed = freed
        except Exception:
            pass
        self.local_models: list[mm.LocalModel] = []
        self.partials: list[mm.PartialDownload] = []
        self.catalog_entries: list[mm.PresetCatalogEntry] = []
        self.selected_catalog_keys: set[str] = set(mm.load_catalog_selection(self.cfg))
        self.hf_results: list[mm.HFRepoSummary] = []
        self.sys_status: dict[str, Any] = {}

        self._local_seq = 0
        self._cat_seq = 0
        self._hf_seq = 0
        self._last_done_jobs: set[str] = set()
        self._starting_model = False
        self._test_seq = 0
        self._test_running = False
        self._test_cancel_event: threading.Event | None = None
        self._status_poll_busy = False
        self._status_poll_id = 0

        self.dl_manager = mm.DownloadManager(
            on_update=lambda: GLib.idle_add(self._refresh_downloads_ui),
            history_file=mm.download_history_path(self.cfg),
        )

        self.toast_overlay = Adw.ToastOverlay()
        main_tv = Adw.ToolbarView()

        # HeaderBar con ViewSwitcher
        hb = Adw.HeaderBar()
        self.view_stack = Adw.ViewStack()
        self.view_switcher = Adw.ViewSwitcher(stack=self.view_stack, policy=Adw.ViewSwitcherPolicy.WIDE)
        hb.set_title_widget(self.view_switcher)

        btn_refresh = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Actualizar inventario y estado")
        btn_refresh.connect("clicked", lambda *_: self.refresh_all())
        hb.pack_start(btn_refresh)

        btn_add_dir = Gtk.Button(icon_name="folder-new-symbolic", tooltip_text="Añadir carpeta local externa de modelos")
        btn_add_dir.connect("clicked", lambda *_: self._pick_external_folder())
        hb.pack_start(btn_add_dir)

        main_tv.add_top_bar(hb)

        # Contenedor vertical: Strip de estado + ViewStack + Bandeja de descargas
        root_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        # Strip superior de estado hardware + :5050
        strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        strip.add_css_class("status-strip")
        self.lbl_server_status = Gtk.Label(label="Comprobando servidor :5050...", xalign=0, hexpand=True)
        self.lbl_hw_status = Gtk.Label(label="VRAM -- | RAM -- | Disco --")
        self.lbl_hw_status.add_css_class("mono-small")
        self.btn_stop_srv = Gtk.Button(label="Detener :5050", sensitive=False)
        self.btn_stop_srv.connect("clicked", lambda *_: self._on_stop_server())

        btn_test_tab = Gtk.Button(label="Probar", tooltip_text="Ir a la pestaña «Probar modelo»")
        btn_test_tab.connect("clicked", lambda *_: self._go_to_test_tab())

        self.btn_open_dsh = self._make_menu_button(
            "Abrir DSH",
            [
                ("Web (navegador)", lambda: self._on_open_dsh_profile("web")),
                ("Android Studio", lambda: self._on_open_dsh_profile("android-studio")),
                ("Game Studio", lambda: self._on_open_dsh_profile("game-studio")),
                ("CAD Studio", lambda: self._on_open_dsh_profile("cad-studio")),
            ],
        )
        self.btn_open_opencode = self._make_menu_button(
            "Abrir OpenCode",
            [
                ("Terminal Mini", lambda: self._on_open_opencode("mini")),
                ("OpenCode Desktop", lambda: self._on_open_opencode("desktop")),
            ],
        )
        strip.append(self.lbl_server_status)
        strip.append(self.lbl_hw_status)
        strip.append(self.btn_stop_srv)
        strip.append(btn_test_tab)
        strip.append(self.btn_open_dsh)
        strip.append(self.btn_open_opencode)
        root_vbox.append(strip)

        # Construcción de las 4 páginas
        self.view_stack.add_titled_with_icon(self._build_local_page(), "local", "Mis modelos", "drive-harddisk-symbolic")
        self.view_stack.add_titled_with_icon(self._build_catalog_page(), "catalog", "Catálogo proyecto", "view-list-symbolic")
        self.view_stack.add_titled_with_icon(self._build_explore_page(), "explore", "Explorar Hugging Face", "system-search-symbolic")
        self.view_stack.add_titled_with_icon(self._build_test_page(), "test", "Probar modelo", "media-playback-start-symbolic")
        self.view_stack.set_vexpand(True)
        root_vbox.append(self.view_stack)

        # Bandeja inferior de descargas (visible cuando hay descargas en curso o historial)
        self.dl_tray = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, visible=False)
        self.dl_tray.add_css_class("downloads-tray")
        dl_hdr_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        dl_hdr = Gtk.Label(label="Descargas en curso / recientes", xalign=0, hexpand=True)
        dl_hdr.add_css_class("heading")
        self.btn_dl_cancel_all = Gtk.Button(label="Cancelar todo")
        self.btn_dl_cancel_all.connect("clicked", lambda *_: self._on_cancel_all_downloads())
        self.btn_dl_clear_finished = Gtk.Button(label="Limpiar finalizadas")
        self.btn_dl_clear_finished.connect("clicked", lambda *_: self._on_clear_finished_downloads())
        self.btn_dl_clean_partials = Gtk.Button(label="Limpiar .part")
        self.btn_dl_clean_partials.connect("clicked", lambda *_: self._on_discard_all_partials())
        dl_hdr_box.append(dl_hdr)
        dl_hdr_box.append(self.btn_dl_cancel_all)
        dl_hdr_box.append(self.btn_dl_clear_finished)
        dl_hdr_box.append(self.btn_dl_clean_partials)
        self.dl_tray.append(dl_hdr_box)
        self.dl_list_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.dl_tray.append(self.dl_list_box)
        root_vbox.append(self.dl_tray)

        main_tv.set_content(root_vbox)
        self.toast_overlay.set_child(main_tv)
        self.set_content(self.toast_overlay)

        self._refresh_downloads_ui()
        if self._startup_cleanup_removed:
            GLib.idle_add(
                self.show_toast,
                f"Limpiados {self._startup_cleanup_removed} archivo(s) .part huérfanos "
                f"({mm.format_bytes(self._startup_cleanup_freed)})",
            )
        self.refresh_all()
        self._load_default_hf_trending()
        self._status_poll_id = GLib.timeout_add(2000, self._poll_system_status)
        self.connect("close-request", self._on_window_close_request)

    def _on_window_close_request(self, *_args: Any) -> bool:
        if self._status_poll_id:
            try:
                GLib.source_remove(self._status_poll_id)
            except Exception:
                pass
            self._status_poll_id = 0
        return False

    def show_toast(self, msg: str) -> None:
        self.toast_overlay.add_toast(Adw.Toast.new(msg))

    def _make_menu_button(self, label: str, items: list[tuple[str, Any]]) -> Gtk.MenuButton:
        mb = Gtk.MenuButton(label=label)
        pop = Gtk.Popover()
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=2,
            margin_top=6,
            margin_bottom=6,
            margin_start=6,
            margin_end=6,
        )
        for text, callback in items:
            b = Gtk.Button(label=text)
            b.add_css_class("flat")
            b.connect("clicked", self._on_menu_item_clicked, pop, callback)
            box.append(b)
        pop.set_child(box)
        mb.set_popover(pop)
        return mb

    def _on_menu_item_clicked(self, _btn: Gtk.Button, pop: Gtk.Popover, callback: Any) -> None:
        pop.popdown()
        callback()

    def _go_to_test_tab(self) -> None:
        self.view_stack.set_visible_child_name("test")

    # --- Página 1: Mis Modelos ---
    def _build_local_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin_top=12, margin_bottom=12, margin_start=16, margin_end=16)
        clamp = Adw.Clamp(maximum_size=1040, vexpand=True)
        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.local_search = Gtk.SearchEntry(placeholder_text="Filtrar modelos locales o externos...", hexpand=True)
        self.local_search.connect("search-changed", lambda *_: self._render_local_list())

        self.local_filter_keys = ["all", "project", "external", "bmoe", "llama", "tabby", "strata", "litert"]
        self.local_filter = Gtk.DropDown.new_from_strings(
            ["Todos", "Solo proyecto", "Solo externos", "BMOE", "llama.cpp", "TabbyAPI", "Strata", "LiteRT"]
        )
        self.local_filter.connect("notify::selected", lambda *_: self._render_local_list())

        btn_pick_file = Gtk.Button(label="+ Archivo .gguf/.litertlm")
        btn_pick_file.connect("clicked", lambda *_: self._pick_external_file())
        btn_pick_dir = Gtk.Button(label="+ Carpeta externa")
        btn_pick_dir.connect("clicked", lambda *_: self._pick_external_folder())
        self.btn_stop_local_model = Gtk.Button(label="Detener modelo activo", sensitive=False)
        self.btn_stop_local_model.add_css_class("destructive-action")
        self.btn_stop_local_model.connect("clicked", lambda *_: self._on_stop_server())

        bar.append(self.local_search)
        bar.append(self.local_filter)
        bar.append(btn_pick_file)
        bar.append(btn_pick_dir)
        bar.append(self.btn_stop_local_model)
        inner.append(bar)

        # Carpetas externas añadidas + .part incompletos
        self.extra_dirs_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6, visible=False)
        inner.append(self.extra_dirs_box)

        self.partials_banner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, visible=False)
        inner.append(self.partials_banner)

        scroll = Gtk.ScrolledWindow(vexpand=True)
        self.local_listbox = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.local_listbox.add_css_class("boxed-list")
        scroll.set_child(self.local_listbox)
        inner.append(scroll)

        clamp.set_child(inner)
        outer.append(clamp)
        return outer

    # --- Página 2: Catálogo del Proyecto ---
    def _build_catalog_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin_top=12, margin_bottom=12, margin_start=16, margin_end=16)
        clamp = Adw.Clamp(maximum_size=1040, vexpand=True)
        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.cat_search = Gtk.SearchEntry(placeholder_text="Buscar en presets del proyecto y catálogo BigMoeOnEdge...", hexpand=True)
        self.cat_search.connect("search-changed", lambda *_: self._render_catalog_list())
        self.cat_filter_keys = ["all", "installed", "missing", "selected", "bmoe", "tabby", "strata", "llama", "litert"]
        self.cat_filter = Gtk.DropDown.new_from_strings(
            ["Todos", "Descargados", "No descargados", "Seleccionados", "BMOE", "TabbyAPI", "Strata", "llama.cpp", "LiteRT"]
        )
        self.cat_filter.connect("notify::selected", lambda *_: self._render_catalog_list())
        bar.append(self.cat_search)
        bar.append(self.cat_filter)
        inner.append(bar)

        hint = Gtk.Label(
            label="Marca la casilla de los modelos que quieras recordar: la selección se guarda y podrás descargarlos de nuevo tras borrarlos.",
            xalign=0,
            wrap=True,
        )
        hint.add_css_class("dim-label")
        inner.append(hint)

        sel_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.lbl_catalog_selection = Gtk.Label(label="0 seleccionados", xalign=0, hexpand=True)
        self.lbl_catalog_selection.add_css_class("dim-label")
        self.btn_clear_catalog_selection = Gtk.Button(label="Limpiar selección")
        self.btn_clear_catalog_selection.set_sensitive(False)
        self.btn_clear_catalog_selection.connect("clicked", lambda *_: self._on_clear_catalog_selection())
        self.btn_download_selected = Gtk.Button(label="Descargar seleccionados")
        self.btn_download_selected.add_css_class("suggested-action")
        self.btn_download_selected.set_sensitive(False)
        self.btn_download_selected.connect("clicked", lambda *_: self._on_download_selected_catalog())
        sel_bar.append(self.lbl_catalog_selection)
        sel_bar.append(self.btn_clear_catalog_selection)
        sel_bar.append(self.btn_download_selected)
        inner.append(sel_bar)

        scroll = Gtk.ScrolledWindow(vexpand=True)
        self.cat_listbox = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.cat_listbox.add_css_class("boxed-list")
        scroll.set_child(self.cat_listbox)
        inner.append(scroll)

        clamp.set_child(inner)
        outer.append(clamp)
        return outer

    # --- Página 3: Explorar Hugging Face ---
    def _build_explore_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin_top=12, margin_bottom=12, margin_start=16, margin_end=16)
        clamp = Adw.Clamp(maximum_size=1040, vexpand=True)
        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.hf_search = Gtk.SearchEntry(placeholder_text="Buscar en Hugging Face (ej: Qwen3.5, DeepSeek, Gemma-4 o usuario/repo)...", hexpand=True)
        self.hf_search.connect("activate", lambda *_: self._run_hf_search())

        self.hf_fmt_keys = ["gguf", "exl3", "all"]
        self.hf_fmt = Gtk.DropDown.new_from_strings(["GGUF", "EXL3 / EXL2", "Todos LLM"])

        self.hf_sort_keys = ["downloads", "likes", "lastModified"]
        self.hf_sort = Gtk.DropDown.new_from_strings(["Más descargados", "Más likes", "Recientes"])

        btn_go = Gtk.Button(label="Buscar")
        btn_go.add_css_class("suggested-action")
        btn_go.connect("clicked", lambda *_: self._run_hf_search())

        btn_inspect = Gtk.Button(label="Abrir repo", tooltip_text="Si escribiste usuario/repo, abre sus cuantizaciones directo")
        btn_inspect.connect("clicked", lambda *_: self._inspect_typed_repo())

        bar.append(self.hf_search)
        bar.append(self.hf_fmt)
        bar.append(self.hf_sort)
        bar.append(btn_go)
        bar.append(btn_inspect)
        inner.append(bar)

        fit_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        lbl_fit = Gtk.Label(label="Filtrar por encaje en este equipo:")
        lbl_fit.add_css_class("dim-label")
        self.hf_fit_filter = Gtk.DropDown.new_from_strings(HF_FIT_FILTER_LABELS)
        self.hf_fit_filter.connect("notify::selected", lambda *_: self._render_hf_results())
        lbl_eng = Gtk.Label(label="Motor:")
        lbl_eng.add_css_class("dim-label")
        self.hf_engine_filter = Gtk.DropDown.new_from_strings(HF_ENGINE_FILTER_LABELS)
        self.hf_engine_filter.connect("notify::selected", lambda *_: self._render_hf_results())
        self.hf_hw_lbl = Gtk.Label(label="Equipo: comprobando VRAM/RAM/disco...", xalign=0, hexpand=True)
        self.hf_hw_lbl.add_css_class("dim-label")
        fit_bar.append(lbl_fit)
        fit_bar.append(self.hf_fit_filter)
        fit_bar.append(lbl_eng)
        fit_bar.append(self.hf_engine_filter)
        fit_bar.append(self.hf_hw_lbl)
        inner.append(fit_bar)

        # Atajos rápidos
        chips_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        lbl_q = Gtk.Label(label="Sugerencias:")
        lbl_q.add_css_class("dim-label")
        chips_bar.append(lbl_q)
        for qtxt in ("Qwen4", "Qwen3.6", "Qwen3.5", "Gemma 4", "DeepSeek", "Mistral", "Coder"):
            b = Gtk.Button(label=qtxt)
            b.add_css_class("flat")
            b.connect("clicked", self._on_quick_hf_chip, qtxt)
            chips_bar.append(b)
        inner.append(chips_bar)

        self.hf_status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, visible=False)
        self.hf_spinner = Gtk.Spinner()
        self.hf_status_lbl = Gtk.Label(label="Buscando en Hugging Face Hub...", xalign=0)
        self.hf_status_row.append(self.hf_spinner)
        self.hf_status_row.append(self.hf_status_lbl)
        inner.append(self.hf_status_row)

        scroll = Gtk.ScrolledWindow(vexpand=True)
        self.hf_listbox = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.hf_listbox.add_css_class("boxed-list")
        scroll.set_child(self.hf_listbox)
        inner.append(scroll)

        clamp.set_child(inner)
        outer.append(clamp)
        return outer

    # --- Página 4: Probar modelo ---
    def _build_test_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin_top=12, margin_bottom=12, margin_start=16, margin_end=16)
        clamp = Adw.Clamp(maximum_size=1040, vexpand=True)
        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        # Cabecera con el modelo activo en :5050
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.test_model_lbl = Gtk.Label(label="Comprobando servidor :5050...", xalign=0, hexpand=True, wrap=True)
        self.test_model_lbl.add_css_class("heading")
        self.test_goto_local_btn = Gtk.Button(label="Ir a Mis modelos")
        self.test_goto_local_btn.add_css_class("flat")
        self.test_goto_local_btn.connect("clicked", lambda *_: self.view_stack.set_visible_child_name("local"))
        header.append(self.test_model_lbl)
        header.append(self.test_goto_local_btn)
        inner.append(header)

        # Chips de prompts rápidos
        chips_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        lbl_q = Gtk.Label(label="Prompts rápidos:")
        lbl_q.add_css_class("dim-label")
        chips_bar.append(lbl_q)
        self.quick_prompts: list[tuple[str, str]] = [
            ("Presentación", "Preséntate en dos frases y explica brevemente tus capacidades como modelo local."),
            ("Python Quicksort", "Implementa quicksort en Python con comentarios claros y un ejemplo de uso."),
            (
                "Razonamiento lógico",
                "Un tren sale de A a las 9:00 a 60 km/h y otro de B a las 9:30 a 90 km/h, separadas por 180 km. "
                "¿A qué hora se cruzan? Razona paso a paso.",
            ),
        ]
        for label, _text in self.quick_prompts:
            b = Gtk.Button(label=label)
            b.add_css_class("flat")
            b.connect("clicked", self._on_test_quick_prompt, label)
            chips_bar.append(b)
        inner.append(chips_bar)

        # Controles compactos: temperatura, max tokens, mostrar pensamiento
        ctrl = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        lbl_temp = Gtk.Label(label="Temperatura")
        lbl_temp.add_css_class("dim-label")
        self.test_temp_spin = Gtk.SpinButton.new_with_range(0.0, 2.0, 0.1)
        self.test_temp_spin.set_digits(1)
        self.test_temp_spin.set_value(0.6)
        self.test_temp_spin.set_width_chars(5)
        lbl_max = Gtk.Label(label="Max tokens")
        lbl_max.add_css_class("dim-label")
        self.test_max_tokens_spin = Gtk.SpinButton.new_with_range(64, 8192, 64)
        self.test_max_tokens_spin.set_value(512)
        self.test_max_tokens_spin.set_width_chars(6)
        lbl_thought = Gtk.Label(label="Mostrar pensamiento")
        lbl_thought.add_css_class("dim-label")
        self.test_thought_switch = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        ctrl.append(lbl_temp)
        ctrl.append(self.test_temp_spin)
        ctrl.append(lbl_max)
        ctrl.append(self.test_max_tokens_spin)
        ctrl.append(lbl_thought)
        ctrl.append(self.test_thought_switch)
        inner.append(ctrl)

        # System prompt desplegable en Adw.ExpanderRow
        sys_grp = Adw.PreferencesGroup()
        self.test_sys_expander = Adw.ExpanderRow(
            title="System prompt",
            subtitle="Instrucciones opcionales de sistema",
        )
        self.test_sys_view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, accepts_tab=False, left_margin=8, right_margin=8, top_margin=8, bottom_margin=8)
        self.test_sys_view.set_size_request(-1, 64)
        sys_scroll = Gtk.ScrolledWindow(min_content_height=64, max_content_height=120)
        sys_scroll.set_child(self.test_sys_view)
        self.test_sys_expander.add_row(sys_scroll)
        sys_grp.add(self.test_sys_expander)
        inner.append(sys_grp)

        # Prompt multilínea con Ctrl+Enter para enviar
        prompt_lbl = Gtk.Label(label="Prompt", xalign=0)
        prompt_lbl.add_css_class("heading")
        inner.append(prompt_lbl)
        self.test_prompt_view = Gtk.TextView(
            wrap_mode=Gtk.WrapMode.WORD_CHAR,
            accepts_tab=False,
            left_margin=8,
            right_margin=8,
            top_margin=8,
            bottom_margin=8,
        )
        self.test_prompt_view.set_size_request(-1, 90)
        prompt_scroll = Gtk.ScrolledWindow(min_content_height=90, max_content_height=160)
        prompt_scroll.set_child(self.test_prompt_view)
        inner.append(prompt_scroll)

        key_ctrl = Gtk.EventControllerKey()
        key_ctrl.connect("key-pressed", self._on_test_prompt_key)
        self.test_prompt_view.add_controller(key_ctrl)

        # Botones Enviar / Detener / Limpiar
        btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.test_btn_send = Gtk.Button(label="Enviar (Ctrl+Enter)")
        self.test_btn_send.add_css_class("suggested-action")
        self.test_btn_send.connect("clicked", lambda *_: self._on_test_send())
        self.test_btn_stop = Gtk.Button(label="Detener", sensitive=False)
        self.test_btn_stop.add_css_class("destructive-action")
        self.test_btn_stop.connect("clicked", lambda *_: self._on_test_stop())
        self.test_btn_clear = Gtk.Button(label="Limpiar")
        self.test_btn_clear.connect("clicked", lambda *_: self._on_test_clear())
        self.test_spinner = Gtk.Spinner()
        btns.append(self.test_btn_send)
        btns.append(self.test_btn_stop)
        btns.append(self.test_btn_clear)
        btns.append(self.test_spinner)
        inner.append(btns)

        # Bloque de razonamiento opcional
        self.test_reasoning_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, visible=False)
        r_lbl = Gtk.Label(label="Pensamiento", xalign=0)
        r_lbl.add_css_class("dim-label")
        self.test_reasoning_view = Gtk.TextView(
            wrap_mode=Gtk.WrapMode.WORD_CHAR,
            editable=False,
            cursor_visible=False,
            left_margin=8,
            right_margin=8,
            top_margin=8,
            bottom_margin=8,
        )
        self.test_reasoning_view.add_css_class("dim-label")
        self.test_reasoning_view.set_size_request(-1, 72)
        r_scroll = Gtk.ScrolledWindow(min_content_height=72, max_content_height=160)
        r_scroll.set_child(self.test_reasoning_view)
        self.test_reasoning_box.append(r_lbl)
        self.test_reasoning_box.append(r_scroll)
        inner.append(self.test_reasoning_box)

        # Respuesta
        resp_lbl = Gtk.Label(label="Respuesta", xalign=0)
        resp_lbl.add_css_class("heading")
        inner.append(resp_lbl)
        self.test_response_view = Gtk.TextView(
            wrap_mode=Gtk.WrapMode.WORD_CHAR,
            editable=False,
            cursor_visible=False,
            left_margin=8,
            right_margin=8,
            top_margin=8,
            bottom_margin=8,
        )
        self.test_response_view.set_size_request(-1, 140)
        resp_scroll = Gtk.ScrolledWindow(vexpand=True, min_content_height=140)
        resp_scroll.set_child(self.test_response_view)
        inner.append(resp_scroll)

        # Barra de métricas en vivo
        metrics = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.test_metric_ttft = Gtk.Label(label="TTFT -- ms")
        self.test_metric_tps = Gtk.Label(label="tok/s --")
        self.test_metric_tokens = Gtk.Label(label="tokens 0")
        self.test_metric_total = Gtk.Label(label="tiempo -- s")
        for m in (self.test_metric_ttft, self.test_metric_tps, self.test_metric_tokens, self.test_metric_total):
            m.add_css_class("mono-small")
            metrics.append(m)
        self.test_fluency_lbl = _make_chip("Esperando...", "chip-muted")
        metrics.append(self.test_fluency_lbl)
        inner.append(metrics)

        clamp.set_child(inner)
        outer.append(clamp)
        return outer

    def _on_test_quick_prompt(self, _btn: Gtk.Button, label: str) -> None:
        for lbl, text in self.quick_prompts:
            if lbl == label:
                self.test_prompt_view.get_buffer().set_text(text)
                break

    def _on_test_prompt_key(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and (state & Gdk.ModifierType.CONTROL_MASK):
            self._on_test_send()
            return True
        return False

    @staticmethod
    def _test_get_text(view: Gtk.TextView) -> str:
        buf = view.get_buffer()
        return str(buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False))

    @staticmethod
    def _test_set_text(view: Gtk.TextView, text: str) -> None:
        view.get_buffer().set_text(text or "")

    def _update_test_metrics(self, stats: dict[str, Any]) -> None:
        ttft = stats.get("ttft_s")
        ttft_txt = f"{float(ttft) * 1000:.0f} ms" if ttft is not None else "-- ms"
        tps = float(stats.get("decode_tps") or 0.0)
        tokens = int(stats.get("tokens") or 0)
        total = float(stats.get("total_s") or 0.0)
        self.test_metric_ttft.set_label(f"TTFT {ttft_txt}")
        self.test_metric_tps.set_label(f"{tps:.1f} tok/s")
        self.test_metric_tokens.set_label(f"{tokens} tokens")
        self.test_metric_total.set_label(f"{total:.2f} s")
        if tokens > 0:
            label = stats.get("fluency_label") or mm.classify_fluency(tps)[0]
            level = stats.get("fluency_level") or mm.classify_fluency(tps)[1]
        else:
            label, level = "Esperando...", "muted"
        self.test_fluency_lbl.set_label(str(label))
        for cls in ("chip-gpu", "chip-hybrid", "chip-nvme", "chip-heavy", "chip-muted"):
            self.test_fluency_lbl.remove_css_class(cls)
        self.test_fluency_lbl.add_css_class(
            {
                "gpu": "chip-gpu",
                "hybrid": "chip-hybrid",
                "nvme": "chip-nvme",
                "heavy": "chip-heavy",
            }.get(str(level), "chip-muted")
        )

    def _finish_test_run(self) -> None:
        self._test_running = False
        self._test_cancel_event = None
        self.test_spinner.stop()
        self.test_btn_send.set_sensitive(True)
        self.test_btn_stop.set_sensitive(False)

    def _on_test_send(self) -> None:
        if self._test_running:
            return
        prompt = self._test_get_text(self.test_prompt_view).strip()
        if not prompt:
            self.show_toast("Escribe un prompt antes de enviar.")
            return
        if not self.sys_status.get("running"):
            self.show_toast("El servidor :5050 no está activo; carga un modelo en «Mis modelos».")
            return
        temperature = float(self.test_temp_spin.get_value())
        max_tokens = int(self.test_max_tokens_spin.get_value())
        system_prompt = self._test_get_text(self.test_sys_view).strip()

        self._test_seq += 1
        seq = self._test_seq
        cancel_event = threading.Event()
        self._test_cancel_event = cancel_event
        self._test_running = True

        self._test_set_text(self.test_response_view, "")
        self._test_set_text(self.test_reasoning_view, "")
        self.test_reasoning_box.set_visible(False)
        self._update_test_metrics({"ttft_s": None, "decode_tps": 0.0, "tokens": 0, "total_s": 0.0})
        self.test_btn_send.set_sensitive(False)
        self.test_btn_stop.set_sensitive(True)
        self.test_spinner.start()

        def on_chunk(c_delta: str, r_delta: str, stats: dict[str, Any]) -> None:
            GLib.idle_add(self._on_test_chunk, seq, c_delta, r_delta, dict(stats))

        def worker() -> None:
            try:
                final_stats = mm.stream_chat_completion(
                    self.cfg,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_chunk=on_chunk,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                GLib.idle_add(self._on_test_error, seq, str(exc))
                return
            GLib.idle_add(self._on_test_done, seq, final_stats)

        threading.Thread(target=worker, daemon=True).start()

    def _on_test_chunk(self, seq: int, c_delta: str, r_delta: str, stats: dict[str, Any]) -> bool:
        if seq != self._test_seq:
            return False
        if c_delta:
            buf = self.test_response_view.get_buffer()
            buf.insert(buf.get_end_iter(), c_delta)
        if r_delta:
            buf = self.test_reasoning_view.get_buffer()
            buf.insert(buf.get_end_iter(), r_delta)
            self.test_reasoning_box.set_visible(self.test_thought_switch.get_active())
        self._update_test_metrics(stats)
        return False

    def _on_test_done(self, seq: int, stats: dict[str, Any]) -> bool:
        if seq != self._test_seq:
            return False
        # Render final completo para no perder el último fragmento pendiente (pending_tag)
        self._test_set_text(self.test_response_view, str(stats.get("content") or ""))
        reasoning = str(stats.get("reasoning") or "")
        self._test_set_text(self.test_reasoning_view, reasoning)
        self.test_reasoning_box.set_visible(bool(reasoning) and self.test_thought_switch.get_active())
        self._update_test_metrics(stats)
        self._finish_test_run()
        if stats.get("cancelled"):
            self.show_toast("Generación detenida.")
        return False

    def _on_test_error(self, seq: int, msg: str) -> bool:
        if seq != self._test_seq:
            return False
        self._finish_test_run()
        self.show_toast(f"Error en la prueba: {msg}")
        return False

    def _on_test_stop(self) -> None:
        if self._test_cancel_event is not None:
            self._test_cancel_event.set()
        self.test_btn_stop.set_sensitive(False)

    def _on_test_clear(self) -> None:
        if self._test_cancel_event is not None:
            self._test_cancel_event.set()
        self._test_seq += 1
        self._test_running = False
        self._test_cancel_event = None
        self.test_spinner.stop()
        self.test_btn_send.set_sensitive(True)
        self.test_btn_stop.set_sensitive(False)
        self._test_set_text(self.test_response_view, "")
        self._test_set_text(self.test_reasoning_view, "")
        self.test_reasoning_box.set_visible(False)
        self._update_test_metrics({"ttft_s": None, "decode_tps": 0.0, "tokens": 0, "total_s": 0.0})

    # --- Refresco de datos ---
    def refresh_all(self) -> None:
        self._local_seq += 1
        lseq = self._local_seq
        self._cat_seq += 1
        cseq = self._cat_seq

        def worker() -> None:
            st = mm.get_system_status(self.cfg)
            models, partials = mm.scan_local_models(self.cfg, include_external=True, presets=self.presets, system_status=st)
            GLib.idle_add(self._apply_local_data, lseq, st, models, partials)

            cat = mm.build_project_catalog(self.cfg, include_bmoe_remote=True, local_models=models)
            GLib.idle_add(self._apply_catalog_data, cseq, cat)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_local_data(
        self,
        seq: int,
        st: dict[str, Any],
        models: list[mm.LocalModel],
        partials: list[mm.PartialDownload],
    ) -> None:
        if seq != self._local_seq:
            return
        self.sys_status = st
        self.local_models = models
        self.partials = partials

        self._update_status_widgets(st)
        self._update_hardware_labels(st)

        self._render_extra_dirs()
        self._render_partials()
        self._render_local_list()

    def _update_status_widgets(self, st: dict[str, Any]) -> None:
        port = st.get("port", 5050)
        if st.get("running"):
            model = (
                st.get("running_model")
                or st.get("served_model")
                or st.get("active_served_model")
                or st.get("active_model")
                or "?"
            )
            backend = st.get("active_backend") or "?"
            ctx = st.get("active_ctx") or "?"
            srv_txt = f"ACTIVO :{port} · {model} ({backend}, ctx {ctx})"
            try:
                esc_port = GLib.markup_escape_text(str(port))
                esc_model = GLib.markup_escape_text(str(model))
                esc_meta = GLib.markup_escape_text(f"({backend}, ctx {ctx})")
                self.lbl_server_status.set_markup(
                    f"<b>ACTIVO :{esc_port} · {esc_model}</b> <span size='small'>{esc_meta}</span>"
                )
            except Exception:
                self.lbl_server_status.set_label(srv_txt)
            self.lbl_server_status.set_tooltip_text(srv_txt)
            self.btn_stop_srv.set_sensitive(True)
            if hasattr(self, "btn_stop_local_model"):
                self.btn_stop_local_model.set_sensitive(True)
            try:
                self.set_title(f"Gestor de Modelos IA · ACTIVO: {model}")
            except Exception:
                pass
        else:
            last = st.get("active_model") or "ninguno"
            srv_txt = f"Servidor :{port} detenido (último: {last})"
            self.lbl_server_status.set_label(srv_txt)
            self.lbl_server_status.set_tooltip_text(srv_txt)
            self.btn_stop_srv.set_sensitive(False)
            if hasattr(self, "btn_stop_local_model"):
                self.btn_stop_local_model.set_sensitive(False)
            try:
                self.set_title("Gestor de Modelos IA · desarrollo-local")
            except Exception:
                pass

        if hasattr(self, "test_model_lbl"):
            if st.get("running"):
                model = st.get("running_model") or st.get("active_model") or "?"
                self.test_model_lbl.set_label(
                    f"Modelo activo :{port} · {model} "
                    f"({st.get('active_backend') or '?'}, ctx {st.get('active_ctx') or '?'})"
                )
                self.test_goto_local_btn.set_visible(False)
            else:
                self.test_model_lbl.set_label(
                    f"Servidor :{port} detenido — carga un modelo desde «Mis modelos» para probarlo."
                )
                self.test_goto_local_btn.set_visible(True)

    def _update_hardware_labels(self, st: dict[str, Any]) -> None:
        vram_txt = f"VRAM {st.get('vram_used_mb', 0)}/{st.get('vram_total_mb', 8188)} MiB"
        ram_txt = f"RAM libre {st.get('ram_avail_mb', 0) / 1024:.1f}/{st.get('ram_total_mb', 15816) / 1024:.1f} GiB"
        disk_txt = f"Disco libre {mm.format_bytes(int(st.get('disk_free_bytes', 0)))}"
        self.lbl_hw_status.set_label(f"{vram_txt} · {ram_txt} · {disk_txt}")
        if hasattr(self, "hf_hw_lbl"):
            self.hf_hw_lbl.set_label(f"Equipo: {vram_txt} · {ram_txt} · {disk_txt}")

    def _poll_system_status(self) -> bool:
        if self._status_poll_busy:
            return True
        self._status_poll_busy = True

        def worker() -> None:
            try:
                st = mm.get_system_status(self.cfg)
            except Exception:
                st = {}
            GLib.idle_add(self._apply_polled_status, st)

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _apply_polled_status(self, st: dict[str, Any]) -> bool:
        self._status_poll_busy = False
        if not st:
            return False
        old = self.sys_status or {}
        sig_keys = ("running", "running_model", "served_model", "active_model", "active_backend", "active_ctx")
        old_sig = tuple(old.get(k) for k in sig_keys)
        new_sig = tuple(st.get(k) for k in sig_keys)
        self.sys_status = st
        self._update_status_widgets(st)
        self._update_hardware_labels(st)
        if new_sig != old_sig:
            self._local_seq += 1
            lseq = self._local_seq

            def scan_worker() -> None:
                models, partials = mm.scan_local_models(
                    self.cfg,
                    include_external=True,
                    presets=self.presets,
                    system_status=st,
                )
                GLib.idle_add(self._apply_local_data, lseq, st, models, partials)

            threading.Thread(target=scan_worker, daemon=True).start()
        return False

    def _render_extra_dirs(self) -> None:
        _clear_box(self.extra_dirs_box)
        dirs = mm.load_extra_local_dirs(self.cfg)
        self.extra_dirs_box.set_visible(bool(dirs))
        if not dirs:
            return
        lbl = Gtk.Label(label="Carpetas externas:")
        lbl.add_css_class("dim-label")
        self.extra_dirs_box.append(lbl)
        for d in dirs:
            b = Gtk.Button(label=f"{d}  ✕", tooltip_text="Dejar de escanear esta carpeta (no borra archivos)")
            b.add_css_class("flat")
            b.connect("clicked", self._on_remove_extra_dir, d)
            self.extra_dirs_box.append(b)

    def _render_partials(self) -> None:
        _clear_box(self.partials_banner)
        self.partials_banner.set_visible(bool(self.partials))
        if self.partials:
            total_sz = sum(max(0, pt.size_bytes) for pt in self.partials)
            hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            lbl = Gtk.Label(
                label=f"{len(self.partials)} descarga(s) incompleta(s) · {mm.format_bytes(total_sz)}",
                xalign=0,
                hexpand=True,
            )
            lbl.add_css_class("dim-label")
            btn_all = Gtk.Button(label="Descartar todas (.part)")
            btn_all.add_css_class("destructive-action")
            btn_all.connect("clicked", lambda *_: self._on_discard_all_partials())
            hdr.append(lbl)
            hdr.append(btn_all)
            self.partials_banner.append(hdr)
        for pt in self.partials:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            lbl = Gtk.Label(
                label=f"Descarga incompleta: {pt.path.name} ({mm.format_bytes(pt.size_bytes)})",
                xalign=0,
                hexpand=True,
            )
            lbl.add_css_class("dim-label")
            btn = Gtk.Button(label="Descartar .part")
            btn.add_css_class("destructive-action")
            btn.connect("clicked", self._on_discard_part, pt.path)
            row.append(lbl)
            row.append(btn)
            self.partials_banner.append(row)

    def _render_local_list(self) -> None:
        _clear_listbox(self.local_listbox)
        q = self.local_search.get_text().strip().lower()
        fkey = self.local_filter_keys[self.local_filter.get_selected()]

        shown = 0
        for m in self.local_models:
            if fkey == "project" and m.source != "project":
                continue
            elif fkey == "external" and m.source != "external":
                continue
            elif fkey in ("bmoe", "llama", "tabby", "strata", "litert") and m.backend != fkey:
                continue

            if q:
                hay = f"{m.name} {m.backend} {m.primary_path} {' '.join(m.preset_keys)}".lower()
                if q not in hay:
                    continue

            shown += 1
            sub_parts = [mm.format_bytes(m.size_bytes)]
            if m.companion_bytes > 0:
                sub_parts[0] += f" (+{mm.format_bytes(m.companion_bytes)} acomp.)"
            if m.shard_count > 1 or m.expected_shards > 1:
                sub_parts.append(f"{m.shard_count}/{m.expected_shards} partes")
            if m.preset_keys:
                sub_parts.append(f"presets: {', '.join(m.preset_keys[:3])}")
            sub_parts.append(str(m.primary_path))

            row = Adw.ActionRow(
                title=GLib.markup_escape_text(m.name),
                subtitle=GLib.markup_escape_text(" · ".join(sub_parts)),
            )

            suffix_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6, valign=Gtk.Align.CENTER)
            if m.is_active:
                suffix_box.append(_make_chip("ACTIVO :5050", "chip-active"))
            suffix_box.append(_make_chip("Externo" if m.source == "external" else "Proyecto", "chip-external" if m.source == "external" else "chip-project"))
            suffix_box.append(_make_chip(m.backend.upper(), "chip-muted"))
            if m.has_vision:
                suffix_box.append(_make_chip("Visión", "chip-vision"))
            if m.fit_label:
                suffix_box.append(_make_chip(m.fit_label, _fit_css_class(m.fit_level)))
            if m.is_symlink:
                suffix_box.append(_make_chip("Enlace", "chip-muted"))

            if m.is_active:
                btn_stop_model = Gtk.Button(label="Detener")
                btn_stop_model.add_css_class("destructive-action")
                btn_stop_model.set_tooltip_text("Detener este modelo activo en :5050")
                btn_stop_model.connect("clicked", lambda *_: self._on_stop_server())
                suffix_box.append(btn_stop_model)

            btn_use = Gtk.Button(label="Usar")
            btn_use.add_css_class("suggested-action")
            btn_use.connect("clicked", self._on_use_local_model, m)
            suffix_box.append(btn_use)

            if m.source == "external" and not m.is_symlink:
                btn_link = Gtk.Button(icon_name="insert-link-symbolic", tooltip_text="Enlazar al proyecto sin copiar bytes")
                btn_link.connect("clicked", self._on_link_external_model, m)
                suffix_box.append(btn_link)

            btn_del = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text="Eliminar del disco")
            btn_del.add_css_class("destructive-action")
            btn_del.connect("clicked", self._on_delete_local_model, m)
            suffix_box.append(btn_del)

            row.add_suffix(suffix_box)
            self.local_listbox.append(row)

        if shown == 0:
            empty = Adw.ActionRow(
                title="No hay modelos que coincidan con el filtro",
                subtitle="Descarga modelos desde 'Catálogo proyecto' o 'Explorar Hugging Face', o añade una carpeta externa.",
            )
            self.local_listbox.append(empty)

    def _apply_catalog_data(self, seq: int, entries: list[mm.PresetCatalogEntry]) -> None:
        if seq != self._cat_seq:
            return
        self.catalog_entries = entries
        try:
            self.selected_catalog_keys = set(mm.load_catalog_selection(self.cfg))
        except Exception:
            pass
        self._render_catalog_list()

    def _selected_catalog_entries(self) -> list[mm.PresetCatalogEntry]:
        return [e for e in self.catalog_entries if mm.catalog_entry_key(e) in self.selected_catalog_keys]

    def _update_catalog_selection_controls(self) -> None:
        selected = self._selected_catalog_entries()
        pending = [e for e in selected if not e.installed]
        self.lbl_catalog_selection.set_text(
            f"{len(selected)} seleccionado(s) · {len(pending)} por descargar"
        )
        self.btn_download_selected.set_label(
            f"Descargar seleccionados ({len(pending)})" if pending else "Descargar seleccionados"
        )
        self.btn_download_selected.set_sensitive(bool(pending))
        self.btn_clear_catalog_selection.set_sensitive(bool(selected))

    def _set_catalog_entry_selected(self, entry: mm.PresetCatalogEntry, selected: bool) -> None:
        key = mm.catalog_entry_key(entry)
        try:
            keys = mm.set_catalog_entry_selected(self.cfg, key, selected)
        except Exception as exc:
            self.show_toast(f"No se pudo guardar la selección: {exc}")
            return
        self.selected_catalog_keys = set(keys)
        entry.selected = selected
        self._update_catalog_selection_controls()

    def _on_catalog_entry_toggled(self, cb: Gtk.CheckButton, entry: mm.PresetCatalogEntry) -> None:
        self._set_catalog_entry_selected(entry, cb.get_active())
        GLib.idle_add(self._render_catalog_list)

    def _on_clear_catalog_selection(self) -> None:
        try:
            mm.save_catalog_selection(self.cfg, [])
        except Exception as exc:
            self.show_toast(f"No se pudo guardar la selección: {exc}")
            return
        self.selected_catalog_keys = set()
        for e in self.catalog_entries:
            e.selected = False
        self._render_catalog_list()
        self.show_toast("Selección del catálogo vaciada")

    def _render_catalog_list(self) -> None:
        _clear_listbox(self.cat_listbox)
        q = self.cat_search.get_text().strip().lower()
        fkey = self.cat_filter_keys[self.cat_filter.get_selected()]

        shown = 0
        for e in self.catalog_entries:
            e.selected = mm.catalog_entry_key(e) in self.selected_catalog_keys
            if fkey == "installed" and not e.installed:
                continue
            elif fkey == "missing" and e.installed:
                continue
            elif fkey == "selected" and not e.selected:
                continue
            elif fkey in ("bmoe", "tabby", "strata", "llama", "litert") and e.backend != fkey:
                continue

            if q:
                hay = f"{e.title} {e.id} {' '.join(e.presets)} {e.desc} {e.backend}".lower()
                if q not in hay:
                    continue

            shown += 1
            meta_line = []
            if e.approx_bytes > 0:
                meta_line.append(mm.format_bytes(e.approx_bytes))
            if e.presets:
                meta_line.append(f"presets: {', '.join(e.presets)}")
            meta_line.append(e.desc)
            row = Adw.ActionRow(
                title=GLib.markup_escape_text(e.title),
                subtitle=GLib.markup_escape_text(" · ".join(meta_line)),
            )
            cb_sel = Gtk.CheckButton()
            cb_sel.set_active(e.selected)
            cb_sel.set_tooltip_text("Recordar este modelo en mi selección del catálogo")
            cb_sel.set_valign(Gtk.Align.CENTER)
            cb_sel.connect("toggled", self._on_catalog_entry_toggled, e)
            row.add_prefix(cb_sel)

            box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6, valign=Gtk.Align.CENTER)
            box.append(_make_chip(e.backend.upper(), "chip-project" if e.source_kind == "project" else "chip-external"))
            if e.selected:
                box.append(_make_chip("Elegido", "chip-active"))
            if e.vision:
                box.append(_make_chip("Visión", "chip-vision"))
            if e.fit_label:
                box.append(_make_chip(e.fit_label, _fit_css_class(e.fit_level)))

            if e.installed:
                box.append(_make_chip("Descargado ✓", "chip-active"))
                btn_use = Gtk.Button(label="Usar")
                btn_use.add_css_class("suggested-action")
                btn_use.connect("clicked", self._on_use_catalog_entry, e)
                box.append(btn_use)
            else:
                has_direct = bool(e.files) or any(k in mm.KNOWN_PRESET_SOURCES for k in ([e.id] + e.presets))
                if has_direct:
                    btn_dl = Gtk.Button(label="Descargar")
                    btn_dl.add_css_class("suggested-action")
                    btn_dl.connect("clicked", self._on_download_catalog_entry, e)
                    box.append(btn_dl)
                elif e.backend == "strata":
                    btn_st = Gtk.Button(label="Arrancar / Auto-descarga")
                    btn_st.connect("clicked", self._on_use_catalog_entry, e)
                    box.append(btn_st)
                else:
                    btn_hf = Gtk.Button(label="Buscar en HF")
                    btn_hf.connect("clicked", self._on_search_catalog_in_hf, e)
                    box.append(btn_hf)

            row.add_suffix(box)
            self.cat_listbox.append(row)

        self._update_catalog_selection_controls()
        if shown == 0:
            self.cat_listbox.append(Adw.ActionRow(title="Sin resultados en el catálogo"))

    # --- Explorador Hugging Face ---
    def _load_default_hf_trending(self) -> None:
        self._run_hf_search()

    def _on_quick_hf_chip(self, _btn: Gtk.Button, text: str) -> None:
        self.hf_search.set_text(text)
        self._run_hf_search()

    def _inspect_typed_repo(self) -> None:
        q = self.hf_search.get_text().strip()
        if "/" not in q:
            self.show_toast("Introduce un identificador 'usuario/repositorio' para abrirlo directamente.")
            return
        HFRepoDialog(self, q).present(self)

    def _run_hf_search(self) -> None:
        q = self.hf_search.get_text().strip()
        fmt = self.hf_fmt_keys[self.hf_fmt.get_selected()]
        sort = self.hf_sort_keys[self.hf_sort.get_selected()]

        self._hf_seq += 1
        seq = self._hf_seq
        self.hf_status_row.set_visible(True)
        self.hf_spinner.start()
        self.hf_status_lbl.set_label(f"Consultando Hugging Face Hub ({fmt.upper()}) y tamaños de variantes...")

        def worker() -> None:
            try:
                res = mm.search_hf_models(
                    self.cfg,
                    q,
                    format_filter=fmt,
                    sort=sort,
                    limit=35,
                    system_status=self.sys_status,
                )
                GLib.idle_add(self._apply_hf_results, seq, res, "")
            except Exception as exc:
                GLib.idle_add(self._apply_hf_results, seq, [], str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_hf_results(self, seq: int, results: list[mm.HFRepoSummary], err: str) -> None:
        if seq != self._hf_seq:
            return
        self.hf_spinner.stop()
        self.hf_status_row.set_visible(False)
        _clear_listbox(self.hf_listbox)

        if err:
            self.hf_listbox.append(Adw.ActionRow(title="Error consultando Hugging Face", subtitle=GLib.markup_escape_text(err)))
            return

        self.hf_results = results
        self._render_hf_results()

    def _render_hf_results(self) -> None:
        _clear_listbox(self.hf_listbox)
        q = self.hf_search.get_text().strip()
        results = self.hf_results
        if "/" in q and not any(r.repo_id.lower() == q.lower() for r in results):
            direct = Adw.ActionRow(title=GLib.markup_escape_text(q), subtitle="Abrir repositorio exacto directamente")
            btn = Gtk.Button(label="Ver archivos / Cuantizaciones")
            btn.add_css_class("suggested-action")
            btn.connect("clicked", lambda *_: HFRepoDialog(self, q).present(self))
            direct.add_suffix(btn)
            self.hf_listbox.append(direct)

        if not results:
            self.hf_listbox.append(Adw.ActionRow(title="No se encontraron repositorios para esa búsqueda"))
            return

        fkey = HF_FIT_FILTER_KEYS[self.hf_fit_filter.get_selected()]
        ekey = HF_ENGINE_FILTER_KEYS[self.hf_engine_filter.get_selected()]
        disk_free = int((self.sys_status or {}).get("disk_free_bytes") or 0)
        visible = [
            r
            for r in results
            if _fit_matches_filter(
                r.fit_level,
                fkey,
                r.size_bytes,
                disk_free,
                verified=r.format_verified,
                engines=r.engines,
            )
            and (ekey == "all" or ekey in r.engines)
        ]
        if not visible:
            self.hf_listbox.append(
                Adw.ActionRow(
                    title="Ningún repositorio cumple los filtros seleccionados",
                    subtitle=f"Se encontraron {len(results)} repositorio(s); prueba con «Todos los tamaños» y «Cualquier motor».",
                )
            )
            return

        for r in visible:
            meta = [f"↓ {r.downloads:,} descargas", f"♥ {r.likes:,} likes", f"actualizado {r.last_modified}"]
            if r.variant_count:
                meta.append(f"{r.variant_count} variante(s)")
            if r.size_bytes:
                best_txt = f"mín {mm.format_bytes(r.size_bytes)}"
                if r.best_variant_label:
                    best_txt += f" ({r.best_variant_label})"
                meta.append(best_txt)
            if (
                r.recommended_variant_label
                and r.recommended_variant_bytes
                and r.recommended_variant_bytes != r.size_bytes
            ):
                meta.append(
                    f"rec. {r.recommended_variant_label} {mm.format_bytes(r.recommended_variant_bytes)}"
                )
            if r.engines:
                meta.append("motores: " + " / ".join(ENGINE_DISPLAY_NAMES.get(e, e) for e in r.engines))
            sub = " · ".join(meta)
            if r.fit_hint:
                sub += f" — {r.fit_hint}"
            if r.verification_note:
                sub += f" · {'✓' if r.format_verified else '⚠'} {r.verification_note}"
            row = Adw.ActionRow(title=GLib.markup_escape_text(r.repo_id), subtitle=GLib.markup_escape_text(sub))
            box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6, valign=Gtk.Align.CENTER)
            box.append(_make_chip(r.format_hint, "chip-project" if r.format_hint == "GGUF" else "chip-hybrid"))
            if r.fit_label:
                box.append(_make_chip(r.fit_label, _fit_css_class(r.fit_level)))
            if r.format_verified:
                box.append(_make_chip("Verificado ✓", "chip-active"))
            elif r.verification_note:
                box.append(_make_chip("Formato ⚠", "chip-external"))
            if r.runnable:
                box.append(_make_chip("Ejecutable aquí ✓", "chip-active"))
            if r.gated:
                gated_chip = _make_chip("Gated", "chip-external")
                gated_chip.set_tooltip_text("Repositorio gated: requiere aceptar términos y token en Hugging Face")
                box.append(gated_chip)
            if r.license:
                box.append(_make_chip(r.license, "chip-muted"))
            if r.size_bytes and disk_free > 0 and r.size_bytes > disk_free:
                box.append(_make_chip("No cabe en disco", "chip-heavy"))
            btn = Gtk.Button(label="Ver archivos / Descargar")
            btn.connect("clicked", self._on_open_hf_repo, r.repo_id, r)
            box.append(btn)
            row.add_suffix(box)
            self.hf_listbox.append(row)

    def _on_open_hf_repo(
        self,
        _btn: Gtk.Button,
        repo_id: str,
        summary: mm.HFRepoSummary | None = None,
    ) -> None:
        HFRepoDialog(self, repo_id, summary=summary).present(self)

    # --- Bandeja de descargas ---
    def _active_download_partial_paths(self) -> set[Path]:
        protected: set[Path] = set()
        for job in self.dl_manager.list_jobs():
            if job.status in ("queued", "downloading", "verifying"):
                for f in job.files:
                    protected.add(Path(f"{f.dest_path}.part"))
        return protected

    def _refresh_downloads_ui(self) -> None:
        jobs = self.dl_manager.list_jobs()
        _clear_box(self.dl_list_box)
        active_jobs = [j for j in jobs if j.status in ("queued", "downloading", "verifying")]
        finished_jobs = [j for j in jobs if j.status not in ("queued", "downloading", "verifying")]
        self.btn_dl_cancel_all.set_sensitive(bool(active_jobs))
        self.btn_dl_clear_finished.set_sensitive(bool(finished_jobs))
        if not jobs:
            self.dl_tray.set_visible(False)
            return

        self.dl_tray.set_visible(True)
        # Mostrar los más recientes (máximo 6 en pantalla)
        for job in jobs[-6:]:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            info = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
            pct = (job.downloaded_bytes / job.total_bytes) if job.total_bytes > 0 else 0.0
            pct = max(0.0, min(1.0, pct))
            speed_txt = f"{job.speed_bps / mm.MIB:.1f} MB/s" if job.speed_bps > 0 else ""

            if job.status == "queued":
                title_txt = f"En cola: {job.title}"
            elif job.status == "downloading":
                title_txt = f"{job.title} — {pct * 100:.1f}% ({mm.format_bytes(job.downloaded_bytes)} / {mm.format_bytes(job.total_bytes)}) {speed_txt} · ETA {_fmt_eta(job.eta_seconds)}"
            elif job.status == "verifying":
                title_txt = f"{job.title} — Verificando SHA-256..."
            elif job.status == "done":
                title_txt = f"✓ Completado: {job.title}"
            elif job.status == "cancelled":
                title_txt = f"Cancelado: {job.title} — archivo parcial eliminado"
            elif job.status == "interrupted":
                title_txt = f"Interrumpida: {job.title} — {job.error}"
            else:
                title_txt = f"Error: {job.title} — {job.error}"

            lbl = Gtk.Label(label=title_txt, xalign=0, ellipsize=Pango.EllipsizeMode.END)
            if job.error:
                lbl.set_tooltip_text(job.error)
            pbar = Gtk.ProgressBar(fraction=1.0 if job.status == "done" else pct)
            info.append(lbl)
            info.append(pbar)
            row.append(info)

            if job.status in ("queued", "downloading", "verifying"):
                bc = Gtk.Button(label="Cancelar")
                bc.add_css_class("destructive-action")
                bc.connect("clicked", lambda _b, jid=job.job_id: self.dl_manager.cancel_job(jid))
                row.append(bc)
            elif job.status in ("cancelled", "error", "interrupted"):
                br = Gtk.Button(label="Reintentar")
                br.add_css_class("suggested-action")
                br.connect("clicked", lambda _b, jid=job.job_id: self._on_retry_download_job(jid))
                row.append(br)
                bq = Gtk.Button(label="Quitar")
                bq.connect("clicked", lambda _b, jid=job.job_id: self._on_remove_download_job(jid))
                row.append(bq)
            elif job.status == "done":
                if job.job_id not in self._last_done_jobs:
                    self._last_done_jobs.add(job.job_id)
                    self.refresh_all()
                if job.result_path:
                    bu = Gtk.Button(label="Usar ahora")
                    bu.add_css_class("suggested-action")
                    bu.connect("clicked", self._on_use_downloaded_job, job)
                    row.append(bu)
                bq = Gtk.Button(label="Quitar")
                bq.connect("clicked", lambda _b, jid=job.job_id: self._on_remove_download_job(jid))
                row.append(bq)

            self.dl_list_box.append(row)

    def _on_cancel_all_downloads(self) -> None:
        n = self.dl_manager.cancel_all()
        if n:
            self.show_toast(f"Cancelando {n} descarga(s)...")
        else:
            self.show_toast("No hay descargas activas.")

    def _on_clear_finished_downloads(self) -> None:
        n = self.dl_manager.clear_finished()
        self.show_toast(f"Limpiadas {n} descarga(s) finalizadas" if n else "No hay descargas finalizadas")
        self._refresh_downloads_ui()

    def _on_retry_download_job(self, job_id: str) -> None:
        job = self.dl_manager.retry_job(job_id)
        if job is not None:
            self.show_toast(f"Reintentando: {job.title}...")
        else:
            self.show_toast("No se puede reintentar ahora mismo.")
        self._refresh_downloads_ui()

    def _on_remove_download_job(self, job_id: str) -> None:
        if self.dl_manager.remove_job(job_id):
            self._refresh_downloads_ui()

    def _on_discard_all_partials(self) -> None:
        protected = self._active_download_partial_paths()
        try:
            freed, removed = mm.cleanup_partial_downloads(
                self.cfg, include_external=True, exclude_paths=protected
            )
        except Exception as exc:
            self.show_toast(f"No se pudieron limpiar los .part: {exc}")
            return
        if removed:
            self.show_toast(f"Limpiados {len(removed)} archivo(s) .part ({mm.format_bytes(freed)})")
        else:
            self.show_toast("No hay archivos .part que limpiar")
        self.refresh_all()

    # --- Acciones ---
    def _on_stop_server(self) -> None:
        self.btn_stop_srv.set_sensitive(False)
        if hasattr(self, "btn_stop_local_model"):
            self.btn_stop_local_model.set_sensitive(False)

        def worker() -> None:
            ok, msg = mm.stop_server(self.cfg)
            GLib.idle_add(self._after_stop, ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _after_stop(self, ok: bool, msg: str) -> None:
        self.show_toast("Servidor :5050 detenido." if ok else f"Aviso al detener: {msg}")
        self.refresh_all()

    def _on_open_dsh(self) -> None:
        ok, msg = mm.launch_dsh_profile(self.cfg, profile="web")
        self.show_toast(msg if ok else f"No se pudo abrir DeepSeek Harness: {msg}")

    def _on_open_dsh_profile(self, profile: str) -> None:
        ok, msg = mm.launch_dsh_profile(self.cfg, profile=profile)
        self.show_toast(msg if ok else f"No se pudo abrir DeepSeek Harness: {msg}")

    def _on_open_opencode(self, mode: str) -> None:
        try:
            ok, msg = mm.launch_opencode_client(self.cfg, mode=mode)
        except Exception as exc:
            self.show_toast(f"No se pudo abrir OpenCode: {exc}")
            return
        self.show_toast(msg if ok else f"No se pudo abrir OpenCode: {msg}")

    def _on_use_local_model(self, _btn: Gtk.Button, m: mm.LocalModel) -> None:
        extra = [m.primary_path.parent] if m.source == "external" else []
        if m.backend in ("tabby", "strata"):
            # TabbyAPI/Strata resuelven por nombre de carpeta/model_ref, no por ruta absoluta.
            target = m.preset_keys[0] if m.preset_keys else m.model_ref
        else:
            target = m.preset_keys[0] if m.preset_keys else str(m.primary_path)
        def_ctx = 131072 if m.backend in ("bmoe", "strata") else 65536
        UseModelDialog(
            self,
            title=m.name,
            target=target,
            default_backend=m.backend,
            has_vision=m.has_vision,
            default_ctx=def_ctx,
            presets=m.preset_keys,
            extra_dirs=extra,
            external_model=m if m.source == "external" else None,
            allowed_engines=mm.compatible_engines_for_backend(m.backend),
            model_path=m.primary_path,
            model_size_bytes=m.size_bytes,
        ).present(self)

    def _on_use_catalog_entry(self, _btn: Gtk.Button, e: mm.PresetCatalogEntry) -> None:
        self._mark_catalog_entry_selected(e)
        presets = e.presets if e.presets else ([e.id] if e.source_kind == "project" else [])
        target = e.id if presets else e.installed_path or e.model_ref
        model_path = Path(e.installed_path) if e.installed and e.installed_path else None
        allowed = (
            mm.engines_for_model_file(model_path, e.backend)
            if model_path is not None
            else [e.backend]
        )
        UseModelDialog(
            self,
            title=e.title,
            target=target,
            default_backend=e.backend,
            has_vision=e.vision,
            default_ctx=e.ctx or 65536,
            presets=presets,
            allowed_engines=allowed,
            model_path=model_path,
            model_size_bytes=e.approx_bytes,
        ).present(self)

    def _mark_catalog_entry_selected(self, entry: mm.PresetCatalogEntry) -> None:
        key = mm.catalog_entry_key(entry)
        if key in self.selected_catalog_keys:
            return
        try:
            keys = mm.set_catalog_entry_selected(self.cfg, key, True)
        except Exception:
            return
        self.selected_catalog_keys = set(keys)
        entry.selected = True
        self._update_catalog_selection_controls()
        GLib.idle_add(self._render_catalog_list)

    def _on_use_downloaded_job(self, _btn: Gtk.Button, job: mm.DownloadJob) -> None:
        p = Path(job.result_path)
        if job.target_backend == "tabby":
            # TabbyAPI espera el nombre de la carpeta dentro de TABBY_DIR/models
            folder_name = ""
            try:
                base = self.cfg.tabby_models_dir.resolve()
                for f in job.files:
                    rel = Path(f.dest_path).resolve().relative_to(base)
                    if rel.parts:
                        folder_name = rel.parts[0]
                        break
            except Exception:
                folder_name = ""
            if not folder_name:
                folder_name = p.parent.name
            target = folder_name
            model_path = self.cfg.tabby_models_dir / folder_name
            extra_dirs: list[Path] = []
        else:
            target = str(p)
            model_path = Path(target)
            extra_dirs = [p.parent]
        allowed = mm.engines_for_model_file(model_path, job.target_backend)
        job_bytes = sum(max(0, int(f.expected_bytes)) for f in job.files)
        if job_bytes <= 0 and p.is_file():
            try:
                job_bytes = p.stat().st_size
            except OSError:
                job_bytes = 0
        UseModelDialog(
            self,
            title=target if job.target_backend == "tabby" else p.name,
            target=target,
            default_backend=job.target_backend,
            has_vision=len(job.files) > 1,
            default_ctx=131072 if job.target_backend == "bmoe" else 65536,
            extra_dirs=extra_dirs,
            allowed_engines=allowed,
            model_path=model_path,
            model_size_bytes=job_bytes,
        ).present(self)

    def _on_download_catalog_entry(self, _btn: Gtk.Button, e: mm.PresetCatalogEntry) -> None:
        self._mark_catalog_entry_selected(e)
        self.show_toast(f"Preparando descarga de {e.title}...")

        def worker() -> None:
            try:
                specs = mm.resolve_preset_download_specs(self.cfg, e, include_vision=True)
                be = e.backend if e.backend in ("bmoe", "llama", "tabby", "litert") else "bmoe"
                GLib.idle_add(self._start_resolved_download, e.title, be, specs)
            except Exception as exc:
                GLib.idle_add(self.show_toast, f"Error resolviendo descarga: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_download_selected_catalog(self) -> None:
        selected = self._selected_catalog_entries()
        pending = [e for e in selected if not e.installed]
        if not pending:
            self.show_toast("No hay modelos seleccionados pendientes de descargar.")
            return
        self.show_toast(f"Preparando descarga de {len(pending)} modelo(s) seleccionado(s)...")

        def worker() -> None:
            all_specs: list[mm.DownloadFileSpec] = []
            ok_entries: list[mm.PresetCatalogEntry] = []
            errors: list[str] = []
            for entry in pending:
                try:
                    specs = mm.resolve_preset_download_specs(self.cfg, entry, include_vision=True)
                except Exception as exc:
                    errors.append(f"{entry.title}: {exc}")
                    continue
                if not specs:
                    errors.append(f"{entry.title}: sin archivos descargables")
                    continue
                all_specs.extend(specs)
                ok_entries.append(entry)
            if not all_specs:
                msg = "No se pudo preparar ninguna descarga: " + "; ".join(errors[:2])
                GLib.idle_add(self.show_toast, msg)
                return
            title = f"Selección de catálogo ({len(ok_entries)} modelo/s)"
            be = ok_entries[0].backend if ok_entries[0].backend in ("bmoe", "llama", "tabby", "litert") else "bmoe"
            GLib.idle_add(self._start_selected_download, title, be, all_specs, errors)

        threading.Thread(target=worker, daemon=True).start()

    def _start_resolved_download(self, title: str, backend: str, specs: list[mm.DownloadFileSpec]) -> None:
        self.dl_manager.start_download(title, backend, specs)
        self.show_toast(f"Descargando {title}...")

    def _start_selected_download(
        self,
        title: str,
        backend: str,
        specs: list[mm.DownloadFileSpec],
        errors: list[str],
    ) -> None:
        self.dl_manager.start_download(title, backend, specs)
        if errors:
            self.show_toast(f"{title} iniciado; omitidos: {'; '.join(errors[:2])}")
        else:
            self.show_toast(f"Descargando {title}...")

    def _on_search_catalog_in_hf(self, _btn: Gtk.Button, e: mm.PresetCatalogEntry) -> None:
        self.view_stack.set_visible_child_name("explore")
        q = e.model_ref.replace(".gguf", "").replace(".litertlm", "")
        self.hf_search.set_text(q)
        if e.backend == "tabby":
            self.hf_fmt.set_selected(1)
        elif e.backend in ("bmoe", "llama"):
            self.hf_fmt.set_selected(0)
        else:
            self.hf_fmt.set_selected(2)
        self._run_hf_search()

    def _on_link_external_model(self, _btn: Gtk.Button, m: mm.LocalModel) -> None:
        target_be = m.backend if m.backend in ("bmoe", "llama", "tabby", "litert") else "bmoe"
        try:
            dest = mm.link_external_model_to_project(self.cfg, m, target_be)
            self.show_toast(f"Enlazado en {dest}")
            self.refresh_all()
        except Exception as exc:
            self.show_toast(f"No se pudo enlazar: {exc}")

    def _on_delete_local_model(self, _btn: Gtk.Button, m: mm.LocalModel) -> None:
        files_preview = "\n".join(f"• {p}" for p in m.all_paths[:4])
        if len(m.all_paths) > 4:
            files_preview += f"\n… y {len(m.all_paths) - 4} archivo(s) más"

        action_word = "Eliminar enlace simbólico" if m.is_symlink else f"Liberar {mm.format_bytes(m.size_bytes)}"
        body = f"{action_word}\n\n{files_preview}\n\nTambién se eliminará de DeepSeek Harness (~/.dsh) y OpenCode."
        if m.is_active:
            body += "\n\n⚠ Este modelo está ACTIVO en :5050; se detendrá el servidor antes de eliminarlo."

        dlg = Adw.AlertDialog(heading=f"¿Eliminar «{m.name}»?", body=body)
        dlg.add_response("cancel", "Cancelar")
        dlg.add_response("delete", "Eliminar")
        dlg.set_default_response("cancel")
        dlg.set_close_response("cancel")
        dlg.set_response_appearance("delete", Adw.ResponseAppearance.DESTRUCTIVE)

        cb_comp: Gtk.CheckButton | None = None
        if m.companion_paths and not m.is_symlink:
            cb_comp = Gtk.CheckButton(
                label=f"Eliminar también acompañantes no compartidos (+{mm.format_bytes(m.companion_bytes)}: mmproj/cachés)",
                active=True,
            )
            dlg.set_extra_child(cb_comp)

        dlg.connect("response", self._confirm_delete_response, m, cb_comp)
        dlg.present(self)

    def _confirm_delete_response(self, _dlg: Adw.AlertDialog, resp: str, m: mm.LocalModel, cb_comp: Gtk.CheckButton | None) -> None:
        if resp != "delete":
            return
        del_comp = cb_comp.get_active() if cb_comp is not None else False

        def worker() -> None:
            try:
                freed, deleted = mm.delete_local_model(
                    self.cfg,
                    m,
                    delete_companions=del_comp,
                    stop_if_active=True,
                    all_models=self.local_models,
                )
                GLib.idle_add(self._after_delete, True, f"Eliminado ({len(deleted)} elemento/s, {mm.format_bytes(freed)} liberados)")
            except Exception as exc:
                GLib.idle_add(self._after_delete, False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _after_delete(self, ok: bool, msg: str) -> None:
        self.show_toast(msg if ok else f"Error eliminando: {msg}")
        self.refresh_all()

    def _on_discard_part(self, _btn: Gtk.Button, p: Path) -> None:
        protected = self._active_download_partial_paths()
        try:
            p_key = str(p.resolve())
        except OSError:
            p_key = str(p)
        if any(str(x.resolve()) == p_key for x in protected):
            self.show_toast("Ese .part pertenece a una descarga activa; cancélala desde la bandeja inferior.")
            return
        try:
            sz = mm._safe_stat_size(p)
            p.unlink(missing_ok=True)
            self.show_toast(f"Descartado {p.name} ({mm.format_bytes(sz)} liberados)")
        except Exception as exc:
            self.show_toast(f"Error descartando .part: {exc}")
        self.refresh_all()

    def _pick_external_folder(self) -> None:
        fd = Gtk.FileDialog(title="Seleccionar carpeta externa con modelos (.gguf / EXL3 / .litertlm)")
        fd.select_folder(self, None, self._on_folder_picked)

    def _on_folder_picked(self, fd: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            folder = fd.select_folder_finish(res)
        except GLib.Error:
            return
        if folder and folder.get_path():
            p = Path(folder.get_path())
            mm.add_extra_local_dir(self.cfg, p)
            self.show_toast(f"Carpeta añadida: {p}")
            self.refresh_all()

    def _pick_external_file(self) -> None:
        fd = Gtk.FileDialog(title="Seleccionar archivo .gguf o .litertlm externo")
        filt = Gtk.FileFilter()
        filt.set_name("Modelos LLM (*.gguf, *.litertlm)")
        filt.add_pattern("*.gguf")
        filt.add_pattern("*.litertlm")
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(filt)
        fd.set_filters(store)
        fd.open(self, None, self._on_file_picked)

    def _on_file_picked(self, fd: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            f = fd.open_finish(res)
        except GLib.Error:
            return
        if f and f.get_path():
            p = Path(f.get_path())
            mm.add_extra_local_dir(self.cfg, p.parent)
            self.show_toast(f"Modelo incorporado desde {p.parent}")
            self.refresh_all()

    def _on_remove_extra_dir(self, _btn: Gtk.Button, d: Path) -> None:
        mm.remove_extra_local_dir(self.cfg, d)
        self.show_toast(f"Carpeta quitada de la vista: {d}")
        self.refresh_all()


class ModelManagerApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id="dev.asistenteiacode.ModelManager")
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.PREFER_DARK)

    def do_activate(self) -> None:
        css = Gtk.CssProvider()
        css.load_from_data(APP_CSS.encode("utf-8"))
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(display, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        win = self.props.active_window
        if win is None:
            win = ModelManagerWindow(self)
        win.present()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--check" in args:
        cfg = mm.load_config()
        print(f"gtk={Gtk.get_major_version()}.{Gtk.get_minor_version()} adw={Adw.get_major_version()}.{Adw.get_minor_version()} project={cfg.project_root}")
        return 0
    app = ModelManagerApp()
    return app.run(sys.argv[:1])


if __name__ == "__main__":
    raise SystemExit(main())
