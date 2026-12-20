#!/usr/bin/env python3
"""Núcleo de gestión local y remota de modelos IA para desarrollo-local (sin dependencias gráficas)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
NON_MAIN_GGUF_RE = re.compile(r"(?:-PLE-|mmproj|vision|dspark)", re.IGNORECASE)
GIB = 1024**3
MIB = 1024**2

USER_AGENT = "asistenteiacode-model-manager/1.0"

# Mapeos conocidos de presets del proyecto a repositorios de descarga directa cuando no están en catalog/models.json
KNOWN_PRESET_SOURCES: dict[str, dict[str, Any]] = {
    "bmoe-minicpm5": {
        "kind": "files",
        "files": [
            {
                "name": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "url": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
            },
            {
                "name": "MiniCPM5-15B-A2.5B-DSpark.gguf",
                "url": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf",
                "optional": True,
            },
        ],
    },
    "bmoe-qwen4-balanced": {
        "kind": "files",
        "files": [
            {
                "name": "Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf",
                "url": "https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced/resolve/main/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf",
            },
            {
                "name": "mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf",
                "url": "https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced/resolve/main/mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf",
                "is_mmproj": True,
            },
        ],
    },
    "bmoe-qwen3.5-uncensored": {
        "kind": "files",
        "files": [
            {
                "name": "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
                "url": "https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
            },
            {
                "name": "mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
                "url": "https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
                "is_mmproj": True,
            },
        ],
    },
    "llama-qwen3.6": {"kind": "hf_gguf", "repo": "unsloth/Qwen3.6-35B-A3B-GGUF", "pattern": "UD-IQ3_XXS"},
    "llama-qwen4": {"kind": "hf_gguf", "repo": "unsloth/Qwen4-35B-A3B-GGUF", "pattern": "UD-IQ2_XS"},
    "llama-qwen3.5": {"kind": "hf_gguf", "repo": "unsloth/Qwen3.5-9B-GGUF", "pattern": "UD-Q4_K_XL"},
    "qwen4": {"kind": "hf_exl3", "repo": "turboderp/Qwen4-35B-A3B-exl3", "branch": "2.17bpw_h3_ng8"},
    "qwen3.5": {"kind": "hf_exl3", "repo": "turboderp/Qwen3.5-9B-exl3", "branch": "3.00bpw"},
    "qwen3.5-4bpw": {"kind": "hf_exl3", "repo": "turboderp/Qwen3.5-9B-exl3", "branch": "4.00bpw"},
    "qwen3-8b": {"kind": "hf_exl3", "repo": "turboderp/Qwen3-8B-exl3", "branch": "4bpw"},
    "lfm2.5": {"kind": "hf_exl3", "repo": "turboderp/LFM2.5-8B-A1B-exl3", "branch": "6.10bpw"},
}


@dataclasses.dataclass
class ManagerConfig:
    """Configuración efectiva de rutas, entorno y endpoints del gestor de modelos."""

    project_root: Path
    env_file: Path
    state_dir: Path
    asistenteia_dir: Path
    tabby_dir: Path
    tabby_models_dir: Path
    litert_models_dir: Path
    llama_models_dir: Path
    bmoe_data_dir: Path
    bmoe_models_dir: Path
    bmoe_mmproj_dir: Path
    strata_dirs: list[Path]
    extra_gguf_dirs: list[Path]
    extra_litert_dirs: list[Path]
    extra_config_file: Path
    cli_bin: Path
    host: str
    port: int
    default_effort: str
    hf_api_base: str
    hf_hub_base: str
    bmoe_catalog_url: str
    dsh_settings_file: Path | None = None
    opencode_config_file: Path | None = None
    catalog_selection_file: Path | None = None
    download_history_file: Path | None = None


@dataclasses.dataclass
class LocalModel:
    """Representa un modelo descargado (del proyecto o externo) agrupado en disco."""

    uid: str
    name: str
    backend: str  # bmoe | llama | tabby | strata | litert | external
    model_ref: str
    primary_path: Path
    all_paths: list[Path]
    companion_paths: list[Path]
    size_bytes: int
    companion_bytes: int
    source: str  # project | external
    source_label: str
    preset_keys: list[str]
    is_active: bool = False
    is_symlink: bool = False
    has_vision: bool = False
    shard_count: int = 1
    expected_shards: int = 1
    fit_level: str = "gpu"
    fit_label: str = ""
    fit_hint: str = ""
    strata_family: str = ""

    @property
    def total_bytes(self) -> int:
        return self.size_bytes + self.companion_bytes


@dataclasses.dataclass
class PartialDownload:
    """Archivo .part incompleto detectado en carpetas de modelos."""

    path: Path
    size_bytes: int
    backend: str


@dataclasses.dataclass
class PresetCatalogEntry:
    """Entrada agrupada del catálogo curado del proyecto y/o catálogo BMOE remoto."""

    id: str
    title: str
    backend: str
    model_ref: str
    presets: list[str]
    ctx: int
    cache: str
    vision: bool
    desc: str
    installed: bool
    installed_path: str = ""
    source_kind: str = "project"  # project | bmoe_remote
    catalog_id: str = ""
    files: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    approx_bytes: int = 0
    fit_level: str = ""
    fit_label: str = ""
    selected: bool = False


@dataclasses.dataclass
class HFRepoSummary:
    """Resultado de búsqueda en Hugging Face Hub."""

    repo_id: str
    author: str
    downloads: int
    likes: int
    last_modified: str
    tags: list[str]
    pipeline_tag: str
    format_hint: str
    size_bytes: int = 0
    variant_count: int = 0
    best_variant_label: str = ""
    recommended_variant_label: str = ""
    recommended_variant_bytes: int = 0
    fit_level: str = ""
    fit_label: str = ""
    fit_hint: str = ""
    gated: bool = False
    license: str = ""
    engines: list[str] = dataclasses.field(default_factory=list)
    architecture: str = ""
    quantization: str = ""
    format_verified: bool = False
    runnable: bool = False
    verification_note: str = ""


@dataclasses.dataclass
class HFDownloadVariant:
    """Variante descargable dentro de un repositorio HF (cuantización GGUF, rama EXL3 o LiteRT)."""

    label: str
    backend_hint: str  # bmoe | llama | tabby | litert
    total_bytes: int
    files: list[dict[str, Any]]
    mmproj_files: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    branch: str = "main"
    fit_level: str = ""
    fit_label: str = ""
    fit_hint: str = ""
    engines: list[str] = dataclasses.field(default_factory=list)
    architecture: str = ""
    quantization: str = ""
    format_verified: bool = False
    verification_note: str = ""


@dataclasses.dataclass
class DownloadFileSpec:
    """Archivo concreto a descargar con URL y ruta de destino."""

    name: str
    url: str
    dest_path: Path
    expected_bytes: int = 0
    expected_sha256: str = ""


@dataclasses.dataclass
class DownloadJob:
    """Estado observable de una descarga en segundo plano."""

    job_id: str
    title: str
    target_backend: str
    files: list[DownloadFileSpec]
    status: str = "queued"  # queued | downloading | verifying | done | error | cancelled
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_bps: float = 0.0
    eta_seconds: float | None = None
    current_file: str = ""
    error: str = ""
    result_path: str = ""
    cancel_requested: bool = False


def format_bytes(num_bytes: int) -> str:
    """Formatea un tamaño en bytes a GiB/MiB/KiB legible."""
    if num_bytes <= 0:
        return "0 B"
    if num_bytes >= GIB:
        return f"{num_bytes / GIB:.2f} GiB"
    if num_bytes >= MIB:
        return f"{num_bytes / MIB:.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KiB"
    return f"{num_bytes} B"


def classify_fit(total_bytes: int, total_vram_mb: int = 8188, total_ram_mb: int = 15816) -> tuple[str, str, str]:
    """Estima cómo encaja el modelo en RTX 4060 Ti 8 GiB VRAM + 15 GiB RAM + NVMe."""
    if total_bytes <= 0:
        return ("unknown", "Tamaño n/d", "Consulta los archivos del repositorio")
    gib = total_bytes / GIB
    vram_fit_gib = max(4.0, (total_vram_mb - 1400) / 1024.0)
    ram_fit_gib = max(8.0, (total_ram_mb - 2000) / 1024.0)
    if gib <= vram_fit_gib:
        return ("gpu", "100% GPU ⚡", f"Cabe íntegro en VRAM ({gib:.1f} GiB ≤ {vram_fit_gib:.1f} GiB útiles)")
    if gib <= ram_fit_gib:
        return ("hybrid", "GPU + RAM", f"Ejecución híbrida GPU+RAM ({gib:.1f} GiB)")
    if gib <= 60.0:
        return ("nvme", "CUDA + NVMe", f"Streaming lossless desde SSD con BMOE/Strata ({gib:.1f} GiB)")
    return ("heavy", "NVMe Pesado ⚠️", f"Modelo muy grande ({gib:.1f} GiB): requiere streaming NVMe y espacio libre")


def _parse_env_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        vals[k] = v
    return vals


def load_config(project_root: Path | None = None) -> ManagerConfig:
    """Construye ManagerConfig respetando .env y variables ASISTENTEIACODE_*."""
    root = Path(os.environ.get("ASISTENTEIACODE_PROJECT_DIR") or project_root or Path(__file__).resolve().parent.parent)
    env_file = Path(os.environ.get("ASISTENTEIACODE_ENV_FILE") or (root / ".env"))
    env_vals = _parse_env_file(env_file)

    def get_cfg(key: str, env_override: str, default: str) -> str:
        if env_override in os.environ:
            return os.environ[env_override]
        if key in env_vals and env_vals[key] != "":
            return env_vals[key]
        return default

    home = Path.home()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local/share"))
    def_data = xdg_data / "asistenteiacode"

    asist_dir = Path(get_cfg("ASISTENTEIA_DIR", "ASISTENTEIACODE_ASISTENTEIA_DIR", str(home / ".asistenteia")))
    tabby_dir = Path(get_cfg("TABBY_DIR", "ASISTENTEIACODE_TABBY_DIR", str(asist_dir / "exllama/tabbyAPI")))
    litert_models = Path(get_cfg("LITERT_MODELS_DIR", "ASISTENTEIACODE_LITERT_MODELS_DIR", str(asist_dir / "models")))
    llama_models = Path(get_cfg("LLAMA_MODELS_DIR", "ASISTENTEIACODE_LLAMA_MODELS_DIR", str(def_data / "models/gguf")))
    bmoe_data = Path(get_cfg("BMOE_DATA_DIR", "ASISTENTEIACODE_BMOE_DATA_DIR", str(home / ".local/share/bigmoeonedge")))
    bmoe_models = Path(get_cfg("BMOE_MODELS_DIR", "ASISTENTEIACODE_BMOE_MODELS_DIR", str(bmoe_data / "models")))
    bmoe_mmproj = Path(get_cfg("BMOE_MMPROJ_DIR", "ASISTENTEIACODE_BMOE_MMPROJ_DIR", str(bmoe_data / "mmproj")))
    state_dir = Path(os.environ.get("ASISTENTEIACODE_STATE_DIR") or (root / "state"))

    strata_candidates: list[Path] = []
    strata_env = get_cfg("STRATA_DATA_DIR", "ASISTENTEIACODE_STRATA_DATA_DIR", "")
    if strata_env:
        strata_candidates.append(Path(strata_env))
    strata_candidates.extend([xdg_data / "strata", home / "Documents/Strata", home / ".strata"])
    strata_dirs = []
    seen_s: set[str] = set()
    for d in strata_candidates:
        key = str(d)
        if key not in seen_s:
            seen_s.add(key)
            strata_dirs.append(d)

    extra_gguf_raw = get_cfg("EXTRA_GGUF_DIRS", "ASISTENTEIACODE_EXTRA_GGUF_DIRS", str(home / "develop/strata/models"))
    extra_gguf_dirs = [Path(p) for p in extra_gguf_raw.split(":") if p.strip()]

    extra_litert_raw = os.environ.get("EXTRA_LITERT_DIRS", "")
    extra_litert_dirs = [Path(p) for p in extra_litert_raw.split(":") if p.strip()]

    extra_cfg_file = Path(
        os.environ.get("ASISTENTEIACODE_EXTRA_DIRS_FILE")
        or (home / ".config/asistenteiacode/extra_model_dirs.json")
    )
    cli_bin = Path(os.environ.get("ASISTENTEIACODE_CLI") or (root / "bin/asistenteiacode"))
    port_raw = get_cfg("PORT", "ASISTENTEIACODE_PORT", "5050")
    port = int(port_raw) if port_raw.isdigit() else 5050
    dsh_settings_file = Path(os.environ.get("ASISTENTEIACODE_DSH_SETTINGS") or (home / ".dsh/settings.yaml"))
    opencode_config_file = Path(
        os.environ.get("ASISTENTEIACODE_OPENCODE_CONFIG") or (home / ".config/opencode/opencode.json")
    )
    catalog_selection_file = Path(
        os.environ.get("ASISTENTEIACODE_CATALOG_SELECTION_FILE")
        or (home / ".config/asistenteiacode/catalog_selection.json")
    )
    download_history_file = Path(
        os.environ.get("ASISTENTEIACODE_DOWNLOAD_HISTORY_FILE")
        or (home / ".config/asistenteiacode/download_history.json")
    )

    return ManagerConfig(
        project_root=root,
        env_file=env_file,
        state_dir=state_dir,
        asistenteia_dir=asist_dir,
        tabby_dir=tabby_dir,
        tabby_models_dir=tabby_dir / "models",
        litert_models_dir=litert_models,
        llama_models_dir=llama_models,
        bmoe_data_dir=bmoe_data,
        bmoe_models_dir=bmoe_models,
        bmoe_mmproj_dir=bmoe_mmproj,
        strata_dirs=strata_dirs,
        extra_gguf_dirs=extra_gguf_dirs,
        extra_litert_dirs=extra_litert_dirs,
        extra_config_file=extra_cfg_file,
        cli_bin=cli_bin,
        host=get_cfg("HOST", "ASISTENTEIACODE_HOST", "127.0.0.1"),
        port=port,
        default_effort=get_cfg("DEFAULT_EFFORT", "ASISTENTEIACODE_DEFAULT_EFFORT", "low"),
        hf_api_base=os.environ.get("ASISTENTEIACODE_HF_API_BASE", "https://huggingface.co/api").rstrip("/"),
        hf_hub_base=os.environ.get("ASISTENTEIACODE_HF_HUB_BASE", "https://huggingface.co").rstrip("/"),
        bmoe_catalog_url=os.environ.get(
            "ASISTENTEIACODE_BMOE_CATALOG_URL",
            "https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/catalog/models.json",
        ),
        dsh_settings_file=dsh_settings_file,
        opencode_config_file=opencode_config_file,
        catalog_selection_file=catalog_selection_file,
        download_history_file=download_history_file,
    )


def load_extra_local_dirs(cfg: ManagerConfig) -> list[Path]:
    """Lee las carpetas locales adicionales guardadas por el usuario."""
    if not cfg.extra_config_file.is_file():
        return []
    try:
        data = json.loads(cfg.extra_config_file.read_text(encoding="utf-8"))
        dirs = data.get("extra_dirs") or []
        return [Path(p) for p in dirs if isinstance(p, str) and p.strip()]
    except Exception:
        return []


def save_extra_local_dirs(cfg: ManagerConfig, dirs: list[Path]) -> None:
    """Guarda la lista deduplicada de carpetas locales externas."""
    cfg.extra_config_file.parent.mkdir(parents=True, exist_ok=True)
    unique: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        s = str(d)
        if s not in seen:
            seen.add(s)
            unique.append(s)
    cfg.extra_config_file.write_text(
        json.dumps({"extra_dirs": unique}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _catalog_selection_path(cfg: ManagerConfig) -> Path:
    env_path = os.environ.get("ASISTENTEIACODE_CATALOG_SELECTION_FILE")
    if env_path:
        return Path(env_path)
    configured = getattr(cfg, "catalog_selection_file", None)
    if configured:
        return Path(configured)
    return Path.home() / ".config/asistenteiacode/catalog_selection.json"


def catalog_entry_key(entry: PresetCatalogEntry) -> str:
    """Clave estable y persistente de una entrada del catálogo (proyecto o BMOE remoto)."""
    kind = "project" if entry.source_kind == "project" else "remote"
    return f"{kind}:{entry.backend}:{entry.model_ref}"


def load_catalog_selection(cfg: ManagerConfig) -> list[str]:
    """Lee las entradas del catálogo marcadas por el usuario para recordarlas/descargarlas."""
    path = _catalog_selection_path(cfg)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    raw = data.get("selected") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        val = str(item or "").strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def save_catalog_selection(cfg: ManagerConfig, keys: list[str] | set[str]) -> list[str]:
    """Persiste la selección de catálogo en ~/.config/asistenteiacode/catalog_selection.json."""
    path = _catalog_selection_path(cfg)
    unique: list[str] = []
    seen: set[str] = set()
    for key in keys:
        val = str(key or "").strip()
        if val and val not in seen:
            seen.add(val)
            unique.append(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"selected": unique}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return unique


def set_catalog_entry_selected(cfg: ManagerConfig, key: str, selected: bool = True) -> list[str]:
    keys = load_catalog_selection(cfg)
    if selected:
        if key not in keys:
            keys.append(key)
    else:
        keys = [k for k in keys if k != key]
    return save_catalog_selection(cfg, keys)


def mark_model_in_catalog_selection(cfg: ManagerConfig, model: LocalModel) -> list[str]:
    """Recuerda en la selección del catálogo un modelo borrado para poder re-descargarlo fácilmente."""
    keys = load_catalog_selection(cfg)
    refs: list[str] = []
    for raw in (model.model_ref, model.name, model.primary_path.name if model.primary_path else ""):
        ref = str(raw or "").strip()
        if ref and ref not in refs:
            refs.append(ref)
    changed = False
    for ref in refs:
        for kind in ("project", "remote"):
            key = f"{kind}:{model.backend}:{ref}"
            if key not in keys:
                keys.append(key)
                changed = True
    if changed:
        return save_catalog_selection(cfg, keys)
    return keys


def add_extra_local_dir(cfg: ManagerConfig, folder: Path) -> list[Path]:
    """Añade una carpeta local externa de modelos y la persiste."""
    dirs = load_extra_local_dirs(cfg)
    norm = folder.expanduser().resolve()
    if norm not in [d.expanduser().resolve() for d in dirs if d.exists()]:
        dirs.append(norm)
    save_extra_local_dirs(cfg, dirs)
    return dirs


def remove_extra_local_dir(cfg: ManagerConfig, folder: Path) -> list[Path]:
    """Elimina una carpeta externa de la lista configurada."""
    target = str(folder.expanduser())
    dirs = [d for d in load_extra_local_dirs(cfg) if str(d) != target]
    save_extra_local_dirs(cfg, dirs)
    return dirs


def load_presets_from_shell(cfg: ManagerConfig) -> list[dict[str, Any]]:
    """Lee PRESET_KEYS y preset_meta directamente desde lib/common.sh."""
    common_sh = cfg.project_root / "lib/common.sh"
    if not common_sh.is_file():
        return []
    script = r"""
source "$1"
for k in $PRESET_KEYS; do
    meta="$(preset_meta "$k" 2>/dev/null || true)"
    [ -n "$meta" ] && printf '%s|%s\n' "$k" "$meta"
done
"""
    env = os.environ.copy()
    env["ASISTENTEIACODE_ENV_FILE"] = str(cfg.env_file)
    proc = subprocess.run(
        ["bash", "-c", script, "bash", str(common_sh)],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
    presets: list[dict[str, Any]] = []
    if proc.returncode != 0:
        return presets
    for line in proc.stdout.splitlines():
        parts = line.split("|")
        if len(parts) < 13:
            continue
        key, be, mref, ctx, cache, vis, tfmt, split, threads, batch, res, lbe = parts[:12]
        desc = "|".join(parts[12:])
        presets.append(
            {
                "key": key,
                "backend": be,
                "model_ref": mref,
                "ctx": int(ctx) if ctx.isdigit() else 0,
                "cache": cache,
                "vision": vis.lower() == "yes",
                "tool_fmt": tfmt,
                "desc": desc,
            }
        )
    return presets


def read_active_state(cfg: ManagerConfig) -> dict[str, str]:
    """Lee state/active.env si existe."""
    return _parse_env_file(cfg.state_dir / "active.env")


def is_server_running(host: str, port: int, timeout: float = 0.6) -> bool:
    """Comprueba si el servidor OpenAI-compatible responde en :port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError:
        return False
    req = urllib.request.Request(f"http://{host}:{port}/v1/models")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def fetch_served_model_id(host: str, port: int, timeout: float = 1.5) -> str:
    """Consulta el modelo realmente servido en :port (/v1/model y /v1/models)."""
    for path in ("/v1/model", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        if path == "/v1/model":
            if isinstance(data, dict) and data.get("id"):
                return str(data["id"])
        else:
            items = data.get("data") if isinstance(data, dict) else None
            if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
    return ""


def get_system_status(cfg: ManagerConfig) -> dict[str, Any]:
    """Obtiene telemetría de servidor activo, GPU VRAM, RAM y espacio en disco."""
    active = read_active_state(cfg)
    host = active.get("ACTIVE_HOST") or cfg.host
    port = int(active["ACTIVE_PORT"]) if (active.get("ACTIVE_PORT") or "").isdigit() else cfg.port
    running = is_server_running(host, port)
    if not running and port != cfg.port and is_server_running(host, cfg.port):
        port = cfg.port
        running = True
    served_live = fetch_served_model_id(host, port) if running else ""
    active_model = active.get("ACTIVE_MODEL", "")
    running_model = (served_live or active_model) if running else ""

    gpu_name, vram_used_mb, vram_total_mb = "", 0, 8188
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            if len(first) >= 3:
                gpu_name = first[0].strip()
                vram_used_mb = int(float(first[1].strip()))
                vram_total_mb = int(float(first[2].strip()))
    except Exception:
        pass

    ram_total_mb, ram_avail_mb = 15816, 0
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        tot_m = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
        avail_m = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
        if tot_m:
            ram_total_mb = int(tot_m.group(1)) // 1024
        if avail_m:
            ram_avail_mb = int(avail_m.group(1)) // 1024
    except Exception:
        pass

    disk_target = cfg.bmoe_models_dir if cfg.bmoe_models_dir.exists() else Path.home()
    disk_free_bytes = 0
    disk_total_bytes = 0
    try:
        usage = shutil.disk_usage(disk_target)
        disk_free_bytes = usage.free
        disk_total_bytes = usage.total
    except Exception:
        pass

    return {
        "running": running,
        "host": host,
        "port": port,
        "active_model": active_model,
        "running_model": running_model,
        "served_model": served_live,
        "active_preset": active.get("ACTIVE_PRESET", ""),
        "active_backend": active.get("ACTIVE_BACKEND", ""),
        "active_served_model": served_live or active.get("ACTIVE_SERVED_MODEL", ""),
        "active_ctx": active.get("ACTIVE_CTX", ""),
        "active_effort": active.get("ACTIVE_EFFORT", ""),
        "active_vision": active.get("ACTIVE_VISION", "no"),
        "gpu_name": gpu_name,
        "vram_used_mb": vram_used_mb,
        "vram_total_mb": vram_total_mb,
        "ram_total_mb": ram_total_mb,
        "ram_avail_mb": ram_avail_mb,
        "disk_free_bytes": disk_free_bytes,
        "disk_total_bytes": disk_total_bytes,
    }


def _iter_files_bounded(root: Path, suffix: str, max_depth: int = 3) -> list[Path]:
    """Recorre archivos por sufijo con profundidad acotada, evitando árboles profundos."""
    found: list[Path] = []
    if not root.is_dir():
        return found
    base_depth = len(root.parts)
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv"}
    for cur_str, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(cur_str)
        depth = len(cur.parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".tmp")]
        for fn in filenames:
            if fn.endswith(suffix):
                found.append(cur / fn)
    return sorted(found)


def _safe_stat_size(p: Path) -> int:
    try:
        if p.is_symlink() and not p.exists():
            return 0
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return p.stat().st_size
    except OSError:
        return 0


def _infer_family_tag(name: str) -> str:
    low = name.lower()
    for tag in ("qwen4", "qwen3.8", "qwen3.6", "qwen3.5", "qwen3", "minicpm5", "gemma-4", "gemma4", "inkling", "deepseek", "llama"):
        if tag in low:
            return tag.replace("gemma-4", "gemma4")
    return ""


def _gguf_stem(filename: str) -> str:
    m = SHARD_RE.match(filename)
    base = m.group("stem") if m else Path(filename).stem
    return re.sub(r"-(?:UD-|Q\d|IQ\d|F16|BF16).*$", "", base, flags=re.IGNORECASE)


def _tabby_dir_is_valid(mdir: Path) -> bool:
    if not mdir.is_dir():
        return False
    for sf in mdir.glob("*.safetensors"):
        try:
            if sf.stat().st_size <= 8:
                continue
            with sf.open("rb") as fh:
                hlen = int.from_bytes(fh.read(8), "little")
            if 1 < hlen <= 104857600 and sf.stat().st_size > hlen + 8:
                return True
        except OSError:
            continue
    return False


def _match_companion_ggufs(main_path: Path, candidates: list[Path]) -> list[Path]:
    """Asocia mmproj / DSpark / PLE al GGUF principal sin falsos positivos entre familias distintas."""
    stem = _gguf_stem(main_path.name).lower()
    family = _infer_family_tag(main_path.name)
    matched: list[Path] = []
    seen: set[Path] = set()

    for c in candidates:
        c_low = c.name.lower()
        if stem and stem in c_low:
            matched.append(c)
            seen.add(c)
    if matched or not family:
        return matched

    for c in candidates:
        if c in seen:
            continue
        if _infer_family_tag(c.name) == family:
            matched.append(c)
    return matched


def collect_partial_downloads(cfg: ManagerConfig, *, include_external: bool = True) -> list[PartialDownload]:
    """Detecta todos los archivos .part huérfanos en directorios gestionados (y opcionalmente externos)."""
    roots: list[tuple[Path, str, int]] = [
        (cfg.bmoe_models_dir, "gguf", 3),
        (cfg.llama_models_dir, "gguf", 3),
        (cfg.bmoe_mmproj_dir, "gguf", 2),
        (cfg.tabby_models_dir, "tabby", 4),
        (cfg.litert_models_dir, "litert", 2),
    ]
    for d in cfg.extra_gguf_dirs:
        roots.append((d, "gguf", 3))
    for d in cfg.extra_litert_dirs:
        roots.append((d, "litert", 2))
    if include_external:
        for d in load_extra_local_dirs(cfg):
            roots.append((d, "gguf", 3))
        for d in (Path.home() / ".lmstudio/models", Path.home() / "Descargas", Path.home() / "Downloads"):
            if d.is_dir():
                roots.append((d, "gguf", 2))

    partials: list[PartialDownload] = []
    seen_roots: set[str] = set()
    seen_files: set[str] = set()
    for root, backend, max_depth in roots:
        if not root.is_dir():
            continue
        try:
            root_key = str(root.resolve())
        except OSError:
            root_key = str(root)
        if root_key in seen_roots:
            continue
        seen_roots.add(root_key)
        for path in _iter_files_bounded(root, ".part", max_depth=max_depth):
            if not path.is_file():
                continue
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            if key in seen_files:
                continue
            seen_files.add(key)
            partials.append(PartialDownload(path=path, size_bytes=_safe_stat_size(path), backend=backend))
    partials.sort(key=lambda p: str(p.path))
    return partials


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def cleanup_partial_downloads(
    cfg: ManagerConfig,
    *,
    include_external: bool = False,
    exclude_paths: set[Path] | list[Path] | None = None,
) -> tuple[int, list[Path]]:
    """Elimina archivos .part huérfanos y devuelve (bytes liberados, rutas borradas)."""
    excluded: set[str] = set()
    for raw in exclude_paths or []:
        p = Path(raw)
        try:
            excluded.add(str(p.resolve()))
        except OSError:
            excluded.add(str(p))

    freed = 0
    removed: list[Path] = []
    touched_dirs: set[Path] = set()
    for partial in collect_partial_downloads(cfg, include_external=include_external):
        path = partial.path
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in excluded:
            continue
        try:
            sz = _safe_stat_size(path)
            path.unlink(missing_ok=True)
            if path.exists():
                continue
            freed += sz
            removed.append(path)
            touched_dirs.add(path.parent)
        except OSError:
            continue

    # Quitar carpetas vacías creadas por descargas EXL3/Tabby canceladas, sin salir de los directorios gestionados.
    managed_roots = [
        cfg.bmoe_models_dir,
        cfg.llama_models_dir,
        cfg.bmoe_mmproj_dir,
        cfg.tabby_models_dir,
        cfg.litert_models_dir,
    ]
    for start_dir in sorted(touched_dirs, key=lambda p: len(p.parts), reverse=True):
        root = next((r for r in managed_roots if _path_is_within(start_dir, r)), None)
        if root is None or not start_dir.is_dir():
            continue
        cur = start_dir
        while cur != root and cur.is_dir():
            try:
                if any(cur.iterdir()):
                    break
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
    return freed, removed


def scan_local_models(
    cfg: ManagerConfig,
    *,
    include_external: bool = True,
    presets: list[dict[str, Any]] | None = None,
    system_status: dict[str, Any] | None = None,
) -> tuple[list[LocalModel], list[PartialDownload]]:
    """Escanea modelos del proyecto y rutas externas, agrupando shards, mmproj y cachés."""
    if presets is None:
        presets = load_presets_from_shell(cfg)
    if system_status is None:
        system_status = get_system_status(cfg)

    vram_total = system_status.get("vram_total_mb") or 8188
    ram_total = system_status.get("ram_total_mb") or 15816
    active_model = system_status.get("active_model", "")
    active_backend = system_status.get("active_backend", "")
    server_up = bool(system_status.get("running"))

    # Índice de presets por (backend, model_ref) y por basename
    presets_by_ref: dict[tuple[str, str], list[str]] = defaultdict(list)
    vision_presets: set[str] = set()
    for p in presets:
        presets_by_ref[(p["backend"], p["model_ref"])].append(p["key"])
        if p.get("vision"):
            vision_presets.add(p["model_ref"])

    models: list[LocalModel] = []
    partials = collect_partial_downloads(cfg, include_external=include_external)
    seen_real_paths: set[str] = set()

    # 1. Recolectar archivos auxiliares mmproj/DSpark/PLE de directorios GGUF conocidos
    companion_pool: list[Path] = []
    gguf_scan_roots: list[tuple[Path, str, str, str]] = [
        (cfg.bmoe_models_dir, "bmoe", "project", "Proyecto · BigMoeOnEdge"),
        (cfg.llama_models_dir, "llama", "project", "Proyecto · llama.cpp"),
    ]
    for d in cfg.extra_gguf_dirs:
        if d.resolve() != cfg.bmoe_models_dir.resolve() if d.exists() else True:
            label = "Proyecto · Ruta extra" if str(cfg.project_root.parent) in str(d) else f"Externo · {d}"
            src = "project" if "strata/models" in str(d) else "external"
            gguf_scan_roots.append((d, "bmoe", src, label))

    if include_external:
        user_extras = load_extra_local_dirs(cfg)
        auto_external = [Path.home() / "Descargas", Path.home() / "Downloads", Path.home() / ".lmstudio/models"]
        known_set = {str(r[0].expanduser()) for r in gguf_scan_roots}
        for ext in user_extras + [d for d in auto_external if d.is_dir()]:
            s = str(ext.expanduser())
            if s not in known_set:
                known_set.add(s)
                gguf_scan_roots.append((ext.expanduser(), "bmoe", "external", f"Externo · {ext.expanduser()}"))

    if cfg.bmoe_mmproj_dir.is_dir():
        companion_pool.extend(_iter_files_bounded(cfg.bmoe_mmproj_dir, ".gguf", max_depth=2))

    for root_dir, _, src_kind, _ in gguf_scan_roots:
        if not root_dir.is_dir():
            continue
        depth = 2 if src_kind == "external" else 3
        for p in _iter_files_bounded(root_dir, ".gguf", max_depth=depth):
            if NON_MAIN_GGUF_RE.search(p.name):
                companion_pool.append(p)

    # Deduplicar companion_pool manteniendo orden
    uniq_companions: list[Path] = []
    seen_comp: set[str] = set()
    for c in companion_pool:
        cs = str(c)
        if cs not in seen_comp and c.exists():
            seen_comp.add(cs)
            uniq_companions.append(c)

    # 2. Agrupar GGUF principales y sus shards
    for root_dir, default_be, source, source_label in gguf_scan_roots:
        if not root_dir.is_dir():
            continue
        shard_groups: dict[tuple[Path, str], list[tuple[int, int, Path]]] = defaultdict(list)
        singles: list[Path] = []
        depth = 2 if source == "external" else 3

        for f in _iter_files_bounded(root_dir, ".gguf", max_depth=depth):
            if not f.exists() or f.stat().st_size <= 0:
                continue
            if NON_MAIN_GGUF_RE.search(f.name):
                continue
            m = SHARD_RE.match(f.name)
            if m:
                shard_groups[(f.parent, m.group("stem"))].append((int(m.group("idx")), int(m.group("total")), f))
            else:
                singles.append(f)

        # Procesar grupos multiparte
        for (parent_dir, stem), items in sorted(shard_groups.items()):
            items.sort(key=lambda t: t[0])
            primary = items[0][2]
            real_key = str(primary.resolve())
            if real_key in seen_real_paths:
                continue
            seen_real_paths.add(real_key)
            all_shards = [it[2] for it in items]
            exp_total = items[0][1]
            size_bytes = sum(_safe_stat_size(p) for p in all_shards)
            matched_comp = _match_companion_ggufs(primary, uniq_companions)
            comp_bytes = sum(_safe_stat_size(c) for c in matched_comp)
            preset_hits = presets_by_ref.get(("bmoe", primary.name), []) + presets_by_ref.get(("llama", primary.name), [])
            backend = "bmoe" if (default_be == "bmoe" or presets_by_ref.get(("bmoe", primary.name))) else "llama"
            if presets_by_ref.get(("llama", primary.name)) and not presets_by_ref.get(("bmoe", primary.name)):
                backend = "llama"
            fit_lvl, fit_lbl, fit_h = classify_fit(size_bytes, vram_total, ram_total)
            is_act = server_up and (active_model == primary.name) and active_backend in ("bmoe", "llama")
            models.append(
                LocalModel(
                    uid=f"{backend}:{primary}",
                    name=primary.name,
                    backend=backend,
                    model_ref=primary.name,
                    primary_path=primary,
                    all_paths=all_shards,
                    companion_paths=matched_comp,
                    size_bytes=size_bytes,
                    companion_bytes=comp_bytes,
                    source=source,
                    source_label=source_label,
                    preset_keys=sorted(set(preset_hits)),
                    is_active=is_act,
                    is_symlink=primary.is_symlink(),
                    has_vision=bool(matched_comp) or (primary.name in vision_presets),
                    shard_count=len(all_shards),
                    expected_shards=exp_total,
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )

        # Procesar GGUF simples
        for f in singles:
            real_key = str(f.resolve())
            if real_key in seen_real_paths:
                continue
            seen_real_paths.add(real_key)
            size_bytes = _safe_stat_size(f)
            matched_comp = _match_companion_ggufs(f, uniq_companions)
            comp_bytes = sum(_safe_stat_size(c) for c in matched_comp)
            preset_hits = presets_by_ref.get(("bmoe", f.name), []) + presets_by_ref.get(("llama", f.name), [])
            backend = default_be
            if presets_by_ref.get(("llama", f.name)) and not presets_by_ref.get(("bmoe", f.name)):
                backend = "llama"
            fit_lvl, fit_lbl, fit_h = classify_fit(size_bytes, vram_total, ram_total)
            is_act = server_up and (active_model == f.name) and active_backend in ("bmoe", "llama")
            models.append(
                LocalModel(
                    uid=f"{backend}:{f}",
                    name=f.name,
                    backend=backend,
                    model_ref=f.name,
                    primary_path=f,
                    all_paths=[f],
                    companion_paths=matched_comp,
                    size_bytes=size_bytes,
                    companion_bytes=comp_bytes,
                    source=source,
                    source_label=source_label,
                    preset_keys=sorted(set(preset_hits)),
                    is_active=is_act,
                    is_symlink=f.is_symlink(),
                    has_vision=bool(matched_comp) or (f.name in vision_presets),
                    shard_count=1,
                    expected_shards=1,
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )

    # 3. Modelos TabbyAPI (EXL3 / EXL2) + carpetas externas en Extra Dirs / HF Hub cache
    tabby_scan: list[tuple[Path, str, str]] = []
    if cfg.tabby_models_dir.is_dir():
        for d in sorted(cfg.tabby_models_dir.iterdir()):
            if _tabby_dir_is_valid(d):
                tabby_scan.append((d, "project", "Proyecto · TabbyAPI"))
    if include_external:
        for ext in load_extra_local_dirs(cfg):
            if not ext.is_dir():
                continue
            if _tabby_dir_is_valid(ext):
                tabby_scan.append((ext, "external", f"Externo · {ext.parent}"))
            else:
                for sub in sorted(ext.iterdir()):
                    if _tabby_dir_is_valid(sub):
                        tabby_scan.append((sub, "external", f"Externo · {ext}"))
        hf_hub = Path.home() / ".cache/huggingface/hub"
        if hf_hub.is_dir():
            for repo_dir in sorted(hf_hub.glob("models--*")):
                snaps = repo_dir / "snapshots"
                if not snaps.is_dir():
                    continue
                for snap in sorted(snaps.iterdir()):
                    if _tabby_dir_is_valid(snap) and any("exl" in repo_dir.name.lower() or "gptq" in repo_dir.name.lower() or "awq" in repo_dir.name.lower() for _ in [1]):
                        pretty = repo_dir.name.replace("models--", "").replace("--", "/")
                        tabby_scan.append((snap, "external", f"Externo · HF Cache ({pretty})"))

    for mdir, src, src_lbl in tabby_scan:
        real_key = str(mdir.resolve())
        if real_key in seen_real_paths:
            continue
        seen_real_paths.add(real_key)
        sz = _safe_stat_size(mdir)
        fit_lvl, fit_lbl, fit_h = classify_fit(sz, vram_total, ram_total)
        has_vis = (mdir / "preprocessor_config.json").is_file() or (mdir.name in vision_presets)
        is_act = server_up and active_backend == "tabby" and active_model == mdir.name
        models.append(
            LocalModel(
                uid=f"tabby:{mdir}",
                name=mdir.name,
                backend="tabby",
                model_ref=mdir.name,
                primary_path=mdir,
                all_paths=[mdir],
                companion_paths=[],
                size_bytes=sz,
                companion_bytes=0,
                source=src,
                source_label=src_lbl,
                preset_keys=sorted(set(presets_by_ref.get(("tabby", mdir.name), []))),
                is_active=is_act,
                is_symlink=mdir.is_symlink(),
                has_vision=has_vis,
                fit_level=fit_lvl,
                fit_label=fit_lbl,
                fit_hint=fit_h,
            )
        )

    # 4. Modelos LiteRT (.litertlm + cachés compiladas)
    litert_dirs: list[tuple[Path, str, str]] = [(cfg.litert_models_dir, "project", "Proyecto · LiteRT-LM")]
    for d in cfg.extra_litert_dirs:
        litert_dirs.append((d, "external", f"Externo · {d}"))
    if include_external:
        for ext in load_extra_local_dirs(cfg) + [Path.home() / "Descargas", Path.home() / "Downloads"]:
            if ext.is_dir() and str(ext) not in {str(x[0]) for x in litert_dirs}:
                litert_dirs.append((ext, "external", f"Externo · {ext}"))

    for ldir, src, src_lbl in litert_dirs:
        if not ldir.is_dir():
            continue
        for lf in sorted(ldir.glob("*.litertlm")):
            if not lf.is_file() or lf.stat().st_size <= 0:
                continue
            real_key = str(lf.resolve())
            if real_key in seen_real_paths:
                continue
            seen_real_paths.add(real_key)
            caches = [c for c in ldir.glob(f"{lf.name}*") if c != lf and c.is_file()]
            sz = _safe_stat_size(lf)
            comp_sz = sum(_safe_stat_size(c) for c in caches)
            fit_lvl, fit_lbl, fit_h = classify_fit(sz, vram_total, ram_total)
            is_act = server_up and active_backend == "litert" and active_model == lf.name
            models.append(
                LocalModel(
                    uid=f"litert:{lf}",
                    name=lf.name,
                    backend="litert",
                    model_ref=lf.name,
                    primary_path=lf,
                    all_paths=[lf],
                    companion_paths=caches,
                    size_bytes=sz,
                    companion_bytes=comp_sz,
                    source=src,
                    source_label=src_lbl,
                    preset_keys=sorted(set(presets_by_ref.get(("litert", lf.name), []))),
                    is_active=is_act,
                    is_symlink=lf.is_symlink(),
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )

    # 5. Modelos Strata (.strata en Strata-data/models/<familia>)
    for sdir in cfg.strata_dirs:
        s_models_dir = sdir / "Strata-data/models"
        if not s_models_dir.is_dir():
            continue
        for sf in sorted(s_models_dir.rglob("*.strata")):
            if not sf.is_file() or sf.stat().st_size < MIB:
                continue
            if "vision" in sf.name.lower():
                continue
            real_key = str(sf.resolve())
            if real_key in seen_real_paths:
                continue
            seen_real_paths.add(real_key)
            family_dir = sf.parent
            companions: list[Path] = []
            for extra_f in sorted(family_dir.iterdir()):
                if extra_f == sf or extra_f.name == f"{sf.name}.done":
                    continue
                if extra_f.is_file():
                    companions.append(extra_f)
            done_marker = Path(f"{sf}.done")
            all_main = [sf] + ([done_marker] if done_marker.is_file() else [])
            # Inferir model_ref estándar (p. ej. qwen4-35b-a3b:Compact)
            variant = sf.stem.split("-")[-1] if "-" in sf.stem else sf.stem
            strata_ref = f"{family_dir.name}:{variant}"
            pack_dir = sdir / f"Strata-data/packs/{family_dir.name}-{variant.lower()}"
            if pack_dir.is_dir():
                companions.append(pack_dir)
            sz = _safe_stat_size(sf)
            comp_sz = sum(_safe_stat_size(c) for c in companions)
            fit_lvl, fit_lbl, fit_h = classify_fit(sz, vram_total, ram_total)
            is_act = server_up and active_backend == "strata" and active_model.lower() == strata_ref.lower()
            models.append(
                LocalModel(
                    uid=f"strata:{sf}",
                    name=sf.name,
                    backend="strata",
                    model_ref=strata_ref,
                    primary_path=sf,
                    all_paths=all_main,
                    companion_paths=companions,
                    size_bytes=sz,
                    companion_bytes=comp_sz,
                    source="project",
                    source_label="Proyecto · Strata",
                    preset_keys=sorted(set(presets_by_ref.get(("strata", strata_ref), []))),
                    is_active=is_act,
                    has_vision=any("vision" in c.name.lower() for c in companions),
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                    strata_family=family_dir.name,
                )
            )

    models.sort(key=lambda m: (0 if m.is_active else 1, 0 if m.source == "project" else 1, -m.total_bytes, m.name.lower()))
    return models, partials


def _dsh_settings_path(cfg: ManagerConfig) -> Path:
    env_path = os.environ.get("ASISTENTEIACODE_DSH_SETTINGS")
    if env_path:
        return Path(env_path)
    configured = getattr(cfg, "dsh_settings_file", None)
    if configured:
        return Path(configured)
    return Path.home() / ".dsh/settings.yaml"


def _opencode_config_path(cfg: ManagerConfig) -> Path:
    env_path = os.environ.get("ASISTENTEIACODE_OPENCODE_CONFIG")
    if env_path:
        return Path(env_path)
    configured = getattr(cfg, "opencode_config_file", None)
    if configured:
        return Path(configured)
    return Path.home() / ".config/opencode/opencode.json"


def _model_client_ids(model: LocalModel) -> set[str]:
    """IDs con los que un modelo puede figurar en DeepSeek Harness y OpenCode."""
    ids: set[str] = set()
    for raw in (model.model_ref, model.name, model.primary_path.name if model.primary_path else ""):
        val = str(raw or "").strip()
        if val:
            ids.add(val)
    if model.backend == "strata":
        # Strata publica el id servido en minúsculas y con ':' convertido en '-' (p. ej. qwen4-35b-a3b-compact).
        for val in list(ids):
            ids.add(val.lower().replace(":", "-"))
    return ids


def _backup_client_config(path: Path) -> None:
    try:
        orig = path.with_name(path.name + ".bak-asistenteiacode.orig")
        bak = path.with_name(path.name + ".bak-asistenteiacode")
        if not orig.exists():
            shutil.copy2(path, orig)
        shutil.copy2(path, bak)
    except OSError:
        pass


def _prune_dsh_yaml_data(data: dict[str, Any], model_ids: set[str]) -> list[str]:
    """Quita los modelos indicados de llm-pi-ai.providers.*.models y arregla el default si apuntaba a uno."""
    removed: list[str] = []
    providers: dict[str, Any] = {}
    llm = data.get("llm-pi-ai")
    if isinstance(llm, dict):
        raw_providers = llm.get("providers")
        if isinstance(raw_providers, dict):
            providers = raw_providers
            for _pname, prov in raw_providers.items():
                if not isinstance(prov, dict):
                    continue
                models = prov.get("models")
                if not isinstance(models, list):
                    continue
                kept: list[Any] = []
                for item in models:
                    if isinstance(item, dict) and item.get("id") in model_ids:
                        removed.append(str(item.get("id")))
                    else:
                        kept.append(item)
                if len(kept) != len(models):
                    prov["models"] = kept

    if removed:
        adm = data.get("agent-default-model")
        if isinstance(adm, dict) and adm.get("model") in model_ids:
            pname = adm.get("provider")
            prov = providers.get(pname) if isinstance(pname, str) else None
            replacement: str | None = None
            if isinstance(prov, dict) and isinstance(prov.get("models"), list):
                for item in prov["models"]:
                    mid = item.get("id") if isinstance(item, dict) else None
                    if mid and mid not in model_ids:
                        replacement = str(mid)
                        break
            if replacement:
                adm["model"] = replacement
            else:
                data.pop("agent-default-model", None)
    return removed


def _find_python_with_yaml() -> str | None:
    candidates = [sys.executable, shutil.which("python3") or "", "/usr/bin/python3"]
    seen: set[str] = set()
    for exe in candidates:
        if not exe or exe in seen or not Path(exe).exists():
            continue
        seen.add(exe)
        try:
            proc = subprocess.run([exe, "-c", "import yaml"], capture_output=True, timeout=10)
        except Exception:
            continue
        if proc.returncode == 0:
            return exe
    return None


def _prune_dsh_settings_via_subprocess(path: Path, model_ids: set[str]) -> list[str]:
    """Ejecuta el recorte YAML con un intérprete que tenga PyYAML (p. ej. tests en venv sin yaml)."""
    exe = _find_python_with_yaml()
    if not exe:
        return []
    lib_dir = str(Path(__file__).resolve().parent)
    code = (
        "import json, sys;"
        "sys.path.insert(0, sys.argv[1]);"
        "import model_manager as mm;"
        "from pathlib import Path;"
        "print(json.dumps(mm._prune_dsh_settings_file(Path(sys.argv[2]), set(sys.argv[3:]))))"
    )
    try:
        proc = subprocess.run(
            [exe, "-c", code, lib_dir, str(path), *sorted(model_ids)],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return []
    try:
        parsed = json.loads(lines[-1])
    except Exception:
        return []
    return [str(x) for x in parsed] if isinstance(parsed, list) else []


def _prune_dsh_settings_file(path: Path, model_ids: set[str]) -> list[str]:
    """Elimina los ids de modelos borrados de DeepSeek Harness (~/.dsh/settings.yaml)."""
    if not path.is_file() or not model_ids:
        return []
    try:
        import yaml
    except ImportError:
        return _prune_dsh_settings_via_subprocess(path, model_ids)

    class Yaml12Loader(yaml.SafeLoader):
        pass

    class Yaml12Dumper(yaml.SafeDumper):
        pass

    # Evita que PyYAML (YAML 1.1) convierta 'off'/'on'/'yes'/'no' en booleanos.
    Yaml12Loader.yaml_implicit_resolvers = {
        k: [(tag, pat) for tag, pat in v if tag != "tag:yaml.org,2002:bool"]
        for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    Yaml12Loader.add_implicit_resolver(
        "tag:yaml.org,2002:bool",
        re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
        list("tTfF"),
    )

    def _str_representer(dumper: Any, value: str) -> Any:
        if value.lower() in ("off", "on", "yes", "no", "y", "n", "true", "false"):
            return dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"')
        return dumper.represent_scalar("tag:yaml.org,2002:str", value)

    Yaml12Dumper.add_representer(str, _str_representer)

    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=Yaml12Loader) or {}
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    removed = _prune_dsh_yaml_data(data, model_ids)
    if not removed:
        return []
    try:
        _backup_client_config(path)
        rendered = yaml.dump(data, Dumper=Yaml12Dumper, sort_keys=False, allow_unicode=True)
        path.write_text(rendered, encoding="utf-8")
    except Exception:
        return []
    return removed


def _prune_opencode_config_file(path: Path, model_ids: set[str]) -> list[str]:
    """Elimina los modelos borrados de OpenCode (~/.config/opencode/opencode.json)."""
    if not path.is_file() or not model_ids:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, dict):
        return []

    removed: list[str] = []
    providers = data.get("providers")
    if isinstance(providers, dict):
        for prov in providers.values():
            if not isinstance(prov, dict):
                continue
            models = prov.get("models")
            if isinstance(models, dict):
                for mid in list(models.keys()):
                    if mid in model_ids:
                        models.pop(mid, None)
                        removed.append(str(mid))
            elif isinstance(models, list):
                kept: list[Any] = []
                for item in models:
                    mid = item.get("id") if isinstance(item, dict) else None
                    if mid in model_ids:
                        removed.append(str(mid))
                    else:
                        kept.append(item)
                if len(kept) != len(models):
                    prov["models"] = kept

    if not removed:
        return []

    # Si el modelo por defecto era el borrado, elegir otro del mismo proveedor o quitar el default.
    model_ref = data.get("model")
    if isinstance(model_ref, str) and "/" in model_ref:
        pname, mid = model_ref.split("/", 1)
        if mid in model_ids:
            prov = providers.get(pname) if isinstance(providers, dict) else None
            replacement: str | None = None
            if isinstance(prov, dict):
                pm = prov.get("models")
                if isinstance(pm, dict):
                    for key in pm:
                        if key not in model_ids:
                            replacement = str(key)
                            break
                elif isinstance(pm, list):
                    for item in pm:
                        item_id = item.get("id") if isinstance(item, dict) else None
                        if item_id and item_id not in model_ids:
                            replacement = str(item_id)
                            break
            if replacement:
                data["model"] = f"{pname}/{replacement}"
            else:
                data.pop("model", None)
    elif isinstance(model_ref, str) and model_ref in model_ids:
        data.pop("model", None)

    try:
        _backup_client_config(path)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        return []
    return removed


def prune_model_from_clients(cfg: ManagerConfig, model: LocalModel) -> dict[str, list[str]]:
    """Quita un modelo borrado de las configuraciones de DeepSeek Harness y OpenCode."""
    result: dict[str, list[str]] = {"dsh": [], "opencode": []}
    model_ids = _model_client_ids(model)
    if not model_ids:
        return result
    result["dsh"] = _prune_dsh_settings_file(_dsh_settings_path(cfg), model_ids)
    result["opencode"] = _prune_opencode_config_file(_opencode_config_path(cfg), model_ids)
    if result["opencode"]:
        opencode_bin = shutil.which("opencode")
        if opencode_bin:
            try:
                subprocess.run([opencode_bin, "reload"], capture_output=True, timeout=5)
            except Exception:
                pass
    return result


def delete_local_model(
    cfg: ManagerConfig,
    model: LocalModel,
    *,
    delete_companions: bool = False,
    stop_if_active: bool = False,
    all_models: list[LocalModel] | None = None,
    prune_clients: bool = True,
) -> tuple[int, list[Path]]:
    """Elimina con seguridad un modelo descargado (incluyendo shards, enlaces y acompañantes no compartidos)."""
    if model.is_active:
        status = get_system_status(cfg)
        if status.get("running"):
            if stop_if_active:
                stop_server(cfg)
            else:
                raise RuntimeError("El modelo está cargado actualmente en el servidor :5050. Detenlo antes de borrarlo.")

    if all_models is None:
        all_models, _ = scan_local_models(cfg, include_external=True)

    # Identificar qué rutas acompañantes usan otros modelos para no borrarlas si se comparten
    shared_companions: set[str] = set()
    for other in all_models:
        if other.uid == model.uid:
            continue
        for p in other.all_paths + other.companion_paths:
            try:
                shared_companions.add(str(p.resolve()))
            except OSError:
                shared_companions.add(str(p))

    freed = 0
    deleted: list[Path] = []

    def _rm_target(p: Path) -> None:
        nonlocal freed
        if p.is_symlink():
            p.unlink(missing_ok=True)
            deleted.append(p)
            return
        if not p.exists():
            return
        sz = _safe_stat_size(p)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        freed += sz
        deleted.append(p)

    def _prune_clients_after_delete() -> None:
        if not prune_clients:
            return
        try:
            prune_model_from_clients(cfg, model)
        except Exception:
            pass
        try:
            mark_model_in_catalog_selection(cfg, model)
        except Exception:
            pass

    # Si es symlink, solo quitamos el enlace principal para no destruir archivos externos originales
    if model.is_symlink:
        _rm_target(model.primary_path)
        _prune_clients_after_delete()
        return freed, deleted

    for p in model.all_paths:
        _rm_target(p)

    if delete_companions:
        for c in model.companion_paths:
            try:
                c_res = str(c.resolve())
            except OSError:
                c_res = str(c)
            if c_res in shared_companions:
                continue
            _rm_target(c)

    if model.backend == "strata" and model.strata_family:
        strata_bin = shutil.which("strata") or str(Path.home() / ".local/bin/strata")
        if Path(strata_bin).exists():
            try:
                subprocess.run([strata_bin, "models", "remove", model.model_ref], capture_output=True, timeout=5)
            except Exception:
                pass
        # Limpiar directorio vacío de familia Strata si ya no queda nada relevante
        fdir = model.primary_path.parent
        if fdir.is_dir() and not any(fdir.iterdir()):
            try:
                fdir.rmdir()
            except OSError:
                pass

    _prune_clients_after_delete()
    return freed, deleted


def link_external_model_to_project(cfg: ManagerConfig, model: LocalModel, target_backend: str) -> Path:
    """Crea un enlace simbólico en la carpeta del motor elegido para usarlo sin duplicar gigas."""
    if target_backend == "bmoe":
        dest_dir = cfg.bmoe_models_dir
    elif target_backend == "llama":
        dest_dir = cfg.llama_models_dir
    elif target_backend == "tabby":
        dest_dir = cfg.tabby_models_dir
    elif target_backend == "litert":
        dest_dir = cfg.litert_models_dir
    else:
        raise ValueError(f"Motor no soportado para enlazar: {target_backend}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    src = model.primary_path.resolve()
    dest = dest_dir / model.primary_path.name
    if dest.exists() or dest.is_symlink():
        return dest
    dest.symlink_to(src)
    return dest


def _http_get_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bmoe_remote_catalog(cfg: ManagerConfig) -> list[dict[str, Any]]:
    """Consulta el catálogo oficial remoto de BigMoeOnEdge."""
    data = _http_get_json(cfg.bmoe_catalog_url, timeout=15)
    items = data if isinstance(data, list) else (data.get("models") or [])
    return [m for m in items if isinstance(m, dict)]


def build_project_catalog(
    cfg: ManagerConfig,
    *,
    include_bmoe_remote: bool = True,
    local_models: list[LocalModel] | None = None,
) -> list[PresetCatalogEntry]:
    """Combina presets curados del proyecto con modelos adicionales del catálogo BMOE remoto."""
    presets = load_presets_from_shell(cfg)
    if local_models is None:
        local_models, _ = scan_local_models(cfg, include_external=True, presets=presets)

    installed_map: dict[tuple[str, str], LocalModel] = {}
    installed_by_name: dict[str, LocalModel] = {}
    for m in local_models:
        installed_map[(m.backend, m.model_ref)] = m
        installed_by_name[m.name] = m

    remote_bmoe: list[dict[str, Any]] = []
    if include_bmoe_remote:
        try:
            remote_bmoe = fetch_bmoe_remote_catalog(cfg)
        except Exception:
            remote_bmoe = []

    remote_by_filename: dict[str, dict[str, Any]] = {}
    for item in remote_bmoe:
        files = item.get("files") or []
        if files and isinstance(files[0], dict) and files[0].get("name"):
            remote_by_filename[files[0]["name"]] = item

    # Agrupar presets por (backend, model_ref) para mostrar una fila limpia con sus variantes de contexto
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    order: list[tuple[str, str]] = []
    for p in presets:
        k = (p["backend"], p["model_ref"])
        if k not in grouped:
            order.append(k)
        grouped[k].append(p)

    entries: list[PresetCatalogEntry] = []
    seen_files: set[str] = set()
    selected_keys = set(load_catalog_selection(cfg))

    for be, mref in order:
        items = grouped[(be, mref)]
        rep = items[0]
        seen_files.add(mref)
        loc = installed_map.get((be, mref)) or installed_by_name.get(mref)
        remote_item = remote_by_filename.get(mref)
        approx = 0
        files_spec: list[dict[str, Any]] = []
        cat_id = ""
        if remote_item:
            cat_id = str(remote_item.get("id") or "")
            files_spec = list(remote_item.get("files") or [])
            approx = sum(int(f.get("bytes") or 0) for f in files_spec)
        if loc and approx == 0:
            approx = loc.size_bytes
        fit_lvl, fit_lbl, _ = classify_fit(approx) if approx > 0 else ("", "", "")
        entries.append(
            PresetCatalogEntry(
                id=rep["key"],
                title=mref,
                backend=be,
                model_ref=mref,
                presets=[x["key"] for x in items],
                ctx=max(x["ctx"] for x in items),
                cache=rep["cache"],
                vision=any(x["vision"] for x in items),
                desc=rep["desc"],
                installed=loc is not None,
                installed_path=str(loc.primary_path) if loc else "",
                source_kind="project",
                catalog_id=cat_id,
                files=files_spec,
                approx_bytes=approx,
                fit_level=fit_lvl,
                fit_label=fit_lbl,
                selected=f"project:{be}:{mref}" in selected_keys,
            )
        )

    # Añadir entradas del catálogo remoto BMOE que aún no estén como presets curados (p. ej. ornith-1.5, deepseek-v4.1-flash)
    for item in remote_bmoe:
        files = item.get("files") or []
        if not files or not isinstance(files[0], dict):
            continue
        fname = str(files[0].get("name") or "")
        if not fname or fname in seen_files:
            continue
        total_b = sum(int(f.get("bytes") or 0) for f in files)
        loc = installed_by_name.get(fname)
        fit_lvl, fit_lbl, _ = classify_fit(total_b)
        title = str(item.get("title") or fname)
        quant = str(item.get("quant") or "")
        blurb = str(item.get("blurb") or "Modelo remoto del catálogo BigMoeOnEdge")
        entries.append(
            PresetCatalogEntry(
                id=str(item.get("id") or fname),
                title=f"{title} ({quant})" if quant else title,
                backend="bmoe",
                model_ref=fname,
                presets=[],
                ctx=131072,
                cache="k8v4",
                vision=False,
                desc=blurb,
                installed=loc is not None,
                installed_path=str(loc.primary_path) if loc else "",
                source_kind="bmoe_remote",
                catalog_id=str(item.get("id") or ""),
                files=list(files),
                approx_bytes=total_b,
                fit_level=fit_lvl,
                fit_label=fit_lbl,
                selected=f"remote:bmoe:{fname}" in selected_keys,
            )
        )

    return entries


def resolve_preset_download_specs(cfg: ManagerConfig, entry: PresetCatalogEntry, include_vision: bool = True) -> list[DownloadFileSpec]:
    """Convierte una entrada del catálogo en archivos DownloadFileSpec listos para descargar."""
    if entry.files:
        specs = [
            DownloadFileSpec(
                name=str(f["name"]),
                url=str(f["url"]),
                dest_path=cfg.bmoe_models_dir / str(f["name"]),
                expected_bytes=int(f.get("bytes") or 0),
                expected_sha256=str(f.get("sha256") or ""),
            )
            for f in entry.files
            if f.get("name") and f.get("url")
        ]
        # Intentar localizar mmproj desde el mismo repo HF si corresponde
        if include_vision and specs and "huggingface.co" in specs[0].url:
            parts = specs[0].url.split("/")
            if len(parts) >= 7:
                repo = f"{parts[3]}/{parts[4]}"
                try:
                    meta = _http_get_json(f"{cfg.hf_api_base}/models/{repo}?blobs=true", timeout=10)
                    mm = [
                        s for s in (meta.get("siblings") or [])
                        if "mmproj" in str(s.get("rfilename", "")).lower() and str(s.get("rfilename", "")).lower().endswith(".gguf")
                    ]
                    chosen = None
                    for pref in ("bf16", "f16", "q8_0", ""):
                        chosen = next((s for s in mm if pref in str(s.get("rfilename", "")).lower()), None)
                        if chosen:
                            break
                    if chosen:
                        rf = str(chosen["rfilename"])
                        specs.append(
                            DownloadFileSpec(
                                name=Path(rf).name,
                                url=f"{cfg.hf_hub_base}/{repo}/resolve/main/{rf}",
                                dest_path=cfg.bmoe_mmproj_dir / Path(rf).name,
                                expected_bytes=int(chosen.get("size") or 0),
                            )
                        )
                except Exception:
                    pass
        return specs

    # Buscar en KNOWN_PRESET_SOURCES por cualquiera de sus presets
    src = None
    for pkey in [entry.id] + entry.presets:
        if pkey in KNOWN_PRESET_SOURCES:
            src = KNOWN_PRESET_SOURCES[pkey]
            break

    if not src:
        raise RuntimeError(
            f"El preset '{entry.id}' no tiene descarga directa automatizada desde catálogo (usa Hugging Face o `strata launch`)."
        )

    if src["kind"] == "files":
        specs = []
        for f in src["files"]:
            is_mm = bool(f.get("is_mmproj"))
            if is_mm and not include_vision:
                continue
            dest = (cfg.bmoe_mmproj_dir / f["name"]) if is_mm else (cfg.bmoe_models_dir / f["name"])
            specs.append(DownloadFileSpec(name=f["name"], url=f["url"], dest_path=dest))
        return specs

    if src["kind"] == "hf_gguf":
        variants = inspect_hf_repo(cfg, src["repo"])
        pat = src["pattern"].lower()
        target_var = next((v for v in variants if pat in v.label.lower()), None)
        if not target_var:
            raise RuntimeError(f"No se encontró cuantización '{src['pattern']}' en {src['repo']}")
        return build_hf_download_specs(
            cfg,
            src["repo"],
            target_var,
            target_backend=entry.backend if entry.backend in ("bmoe", "llama") else "llama",
            include_mmproj=include_vision,
        )

    if src["kind"] == "hf_exl3":
        variants = inspect_hf_repo(cfg, src["repo"])
        target_var = next((v for v in variants if v.branch == src["branch"]), None)
        if not target_var:
            raise RuntimeError(f"No se encontró rama '{src['branch']}' en {src['repo']}")
        return build_hf_download_specs(cfg, src["repo"], target_var, target_backend="tabby", include_mmproj=False)

    raise RuntimeError(f"Tipo de origen desconocido para {entry.id}")


def compatible_engines_for_backend(backend: str) -> list[str]:
    """Motores que pueden ejecutar un modelo de este formato/backend."""
    if backend in ("bmoe", "llama"):
        return ["bmoe", "llama"]
    if backend in ("tabby", "litert", "strata"):
        return [backend]
    return []


def engines_for_model_file(path: Path | str, backend_hint: str = "") -> list[str]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".gguf":
        return ["bmoe", "llama"]
    if suffix == ".litertlm":
        return ["litert"]
    if suffix == ".strata":
        return ["strata"]
    return compatible_engines_for_backend(backend_hint)


def recommended_engine_for_fit(fit_level: str, engines: list[str], backend_hint: str = "") -> str:
    """Elige el motor más adecuado para el encaje en hardware de este equipo."""
    if not engines:
        return ""
    if "llama" in engines and fit_level == "gpu":
        return "llama"
    if "bmoe" in engines and fit_level in ("hybrid", "nvme", "heavy"):
        return "bmoe"
    if backend_hint in engines:
        return backend_hint
    return engines[0]


def recommended_runtime_defaults(
    system_status: dict[str, Any] | None,
    *,
    backend: str = "",
    model_bytes: int = 0,
    engines: list[str] | None = None,
    preset: dict[str, Any] | None = None,
    force_engine: bool = False,
    fallback_ctx: int = 65536,
) -> dict[str, Any]:
    """Valores por defecto de motor/contexto/KV/effort calibrados para el hardware disponible."""
    st = system_status or {}
    vram_total_mb = int(st.get("vram_total_mb") or 8188)
    ram_total_mb = int(st.get("ram_total_mb") or 15816)
    allowed = list(engines if engines is not None else compatible_engines_for_backend(backend))
    if model_bytes > 0:
        fit_level, fit_label, fit_hint = classify_fit(model_bytes, vram_total_mb, ram_total_mb)
    else:
        fit_level, fit_label, fit_hint = "unknown", "Tamaño n/d", "Consulta los archivos del modelo"
    preset_backend = str(preset.get("backend") or "") if preset else ""
    if preset and preset_backend in allowed:
        engine = preset_backend
    elif force_engine and backend in allowed:
        engine = backend
    elif backend in ("bmoe", "llama") and allowed:
        engine = recommended_engine_for_fit(fit_level, allowed, backend)
    elif backend in allowed:
        engine = backend
    else:
        engine = allowed[0] if allowed else backend

    cache = {"bmoe": "k8v4", "llama": "q8_0", "tabby": "6,4", "strata": "int8", "litert": "none"}.get(engine, "k8v4")
    allowed_ctx = [8192, 16384, 32768, 65536, 131072, 262144]
    ctx = fallback_ctx if fallback_ctx in allowed_ctx else 65536
    effort = "low"

    if preset and preset_backend == engine:
        pctx = int(preset.get("ctx") or 0)
        if pctx > 0:
            ctx = pctx
        pcache = str(preset.get("cache") or "")
        if pcache:
            cache = pcache
    else:
        if engine == "llama":
            if fit_level == "gpu":
                ctx, cache = 65536, "q8_0"
                usable_bytes = max(0, vram_total_mb - 1400) * MIB
                if model_bytes > 0 and usable_bytes > 0 and model_bytes > usable_bytes * 0.85:
                    ctx, cache = 32768, "q4_0"
            elif fit_level == "hybrid":
                ctx, cache = 32768, "q8_0"
            else:
                ctx, cache = 32768, "q8_0"
        elif engine == "bmoe":
            cache = "k8v4"
            if fit_level == "nvme":
                ctx = 131072
            elif fit_level == "heavy":
                ctx = 65536
            else:
                ctx = 65536
        elif engine == "tabby":
            ctx, cache = 32768, "Q8"
        elif engine == "strata":
            ctx = 65536 if fit_level != "heavy" else 32768
            cache = "int8"
        elif engine == "litert":
            ctx, cache = 32768, "none"

    if ctx not in allowed_ctx:
        lower = [c for c in allowed_ctx if c <= ctx]
        ctx = lower[-1] if lower else 8192
    return {
        "engine": engine,
        "ctx": ctx,
        "cache": cache,
        "effort": effort,
        "fit_level": fit_level,
        "fit_label": fit_label,
        "fit_hint": fit_hint,
        "engines": allowed,
    }


def infer_quantization_from_name(name: str) -> str:
    low = name.lower()
    m = re.search(r"(?:^|[^a-z0-9])((?:i?q\d+(?:_[a-z0-9]+)*)|f16|bf16|fp16|fp8)(?=$|[^a-z0-9])", low)
    if m:
        return m.group(1).upper()
    m = re.search(r"(\d+(?:\.\d+)?)\s*bpw", low)
    if m:
        return f"EXL3 {m.group(1)}bpw"
    if "exl3" in low:
        return "EXL3"
    if "exl2" in low:
        return "EXL2"
    return ""


def _http_get_range(url: str, max_bytes: int = 65536, timeout: int = 10) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": f"bytes=0-{max(0, max_bytes - 1)}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(max_bytes)
    except Exception:
        return b""


def _parse_gguf_architecture(data: bytes) -> str:
    if len(data) < 24 or data[:4] != b"GGUF":
        return ""
    try:
        version = struct.unpack_from("<I", data, 4)[0]
        if version < 2:
            return ""
        off = 24
        fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def read_str(o: int) -> tuple[str, int]:
            if o + 8 > len(data):
                raise ValueError
            n = struct.unpack_from("<Q", data, o)[0]
            o += 8
            if n > 4096 or o + n > len(data):
                raise ValueError
            return data[o : o + n].decode("utf-8", "replace"), o + n

        def skip_val(o: int, vtype: int) -> int:
            if vtype in fixed_sizes:
                o += fixed_sizes[vtype]
                if o > len(data):
                    raise ValueError
                return o
            if vtype == 8:
                _s, o = read_str(o)
                return o
            if vtype == 9:
                if o + 12 > len(data):
                    raise ValueError
                elem_type = struct.unpack_from("<I", data, o)[0]
                o += 4
                count = struct.unpack_from("<Q", data, o)[0]
                o += 8
                if elem_type in fixed_sizes:
                    total = count * fixed_sizes[elem_type]
                    if total > len(data) - o:
                        raise ValueError
                    return o + total
                for _i in range(min(count, 4096)):
                    o = skip_val(o, elem_type)
                return o
            raise ValueError

        while off < len(data):
            key, off = read_str(off)
            if off + 4 > len(data):
                break
            vtype = struct.unpack_from("<I", data, off)[0]
            off += 4
            if key == "general.architecture":
                if vtype == 8:
                    value, _ = read_str(off)
                    return value
                return ""
            off = skip_val(off, vtype)
    except Exception:
        return ""
    return ""


def _verify_gguf_url(url: str) -> tuple[bool, str, str]:
    data = _http_get_range(url, 65536, timeout=10)
    if len(data) < 4:
        return False, "", "No se pudo verificar la cabecera GGUF del servidor"
    if data[:4] != b"GGUF":
        return False, "", "El archivo no tiene cabecera GGUF válida (formato incompatible)"
    arch = _parse_gguf_architecture(data)
    if arch:
        return True, arch, f"GGUF verificado (arquitectura {arch})"
    return True, "", "GGUF verificado (cabecera válida)"


def _verify_hf_variant_files(
    cfg: ManagerConfig,
    repo_id: str,
    branch: str,
    backend_hint: str,
    label: str,
    files: list[dict[str, Any]],
    total_bytes: int,
) -> tuple[bool, str, str]:
    repo_clean = repo_id.strip()
    branch_q = urllib.parse.quote(branch or "main", safe="")
    if backend_hint in ("bmoe", "llama"):
        main_file = ""
        for f in files:
            rf = str(f.get("rfilename") or "")
            if rf.lower().endswith(".gguf") and "mmproj" not in rf.lower():
                main_file = rf
                break
        if not main_file:
            return False, "", "No se encontró archivo GGUF principal"
        url = f"{cfg.hf_hub_base}/{repo_clean}/resolve/{branch_q}/{urllib.parse.quote(main_file, safe='/')}"
        return _verify_gguf_url(url)
    if backend_hint == "tabby":
        names = [Path(str(f.get("rfilename") or "")).name.lower() for f in files]
        weights = [n for n in names if n.endswith(".safetensors")]
        has_config = "config.json" in names
        has_tokenizer = any(
            ("tokenizer" in n or n in ("vocab.json", "tokenizer.model", "spiece.model")) for n in names
        )
        if not weights:
            return False, "", "No se encontraron pesos .safetensors"
        if not has_config:
            return False, "", "Falta config.json para cargar el modelo en EXL3/TabbyAPI"
        note = f"EXL3/safetensors verificado ({len(weights)} archivo(s) de pesos)"
        if not has_tokenizer:
            note += "; sin tokenizer detectado (puede requerir archivos extra)"
        return True, "", note
    if backend_hint == "litert":
        if total_bytes <= 0:
            return False, "", "Archivo .litertlm sin tamaño válido"
        return True, "", "Archivo LiteRT (.litertlm) detectado para LiteRT-LM"
    return False, "", "Motor compatible no identificado"


def _apply_hf_variant_metadata(
    cfg: ManagerConfig,
    repo_id: str,
    variants: list[HFDownloadVariant],
) -> list[HFDownloadVariant]:
    if not variants:
        return variants

    def _fill(variant: HFDownloadVariant) -> None:
        variant.engines = compatible_engines_for_backend(variant.backend_hint)
        q = infer_quantization_from_name(variant.label)
        if not q:
            for f in variant.files:
                q = infer_quantization_from_name(str(f.get("rfilename") or ""))
                if q:
                    break
        variant.quantization = q
        verified, arch, note = _verify_hf_variant_files(
            cfg,
            repo_id,
            variant.branch,
            variant.backend_hint,
            variant.label,
            variant.files,
            variant.total_bytes,
        )
        variant.format_verified = verified
        variant.architecture = arch
        variant.verification_note = note

    try:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(6, max(1, len(variants)))) as pool:
            list(pool.map(_fill, variants))
    except Exception:
        for variant in variants:
            try:
                _fill(variant)
            except Exception:
                pass
    return variants


def _hf_sibling_variants(siblings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agrupa hermanos HF en variantes con etiqueta, tamaño, backend y archivos."""
    ggufs = [s for s in siblings if str(s.get("rfilename") or "").lower().endswith(".gguf")]
    if ggufs:
        shard_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        singles: list[dict[str, Any]] = []
        for s in ggufs:
            rf = str(s.get("rfilename") or "")
            if "mmproj" in rf.lower():
                continue
            fname = Path(rf).name
            sz = _hf_file_size(s)
            m = SHARD_RE.match(fname)
            if m:
                group_key = str(Path(rf).parent / m.group("stem")) if "/" in rf else m.group("stem")
                shard_groups[group_key].append({"rfilename": rf, "size": sz, "idx": int(m.group("idx"))})
            else:
                singles.append({"rfilename": rf, "size": sz})
        variants: list[dict[str, Any]] = []
        for gname, flist in sorted(shard_groups.items()):
            tot = sum(int(f.get("size") or 0) for f in flist)
            if tot > 0:
                variants.append(
                    {
                        "label": f"{gname} ({len(flist)} partes)",
                        "size": tot,
                        "backend_hint": "bmoe",
                        "files": [{"rfilename": f["rfilename"], "size": f["size"]} for f in flist],
                    }
                )
        for f in sorted(singles, key=lambda x: x["rfilename"]):
            sz = int(f.get("size") or 0)
            if sz > 0:
                variants.append(
                    {
                        "label": str(f["rfilename"]),
                        "size": sz,
                        "backend_hint": "bmoe",
                        "files": [{"rfilename": str(f["rfilename"]), "size": sz}],
                    }
                )
        if variants:
            return variants

    literts = [s for s in siblings if str(s.get("rfilename") or "").lower().endswith(".litertlm")]
    if literts:
        out: list[dict[str, Any]] = []
        for s in sorted(literts, key=lambda x: str(x.get("rfilename") or "")):
            sz = _hf_file_size(s)
            if sz > 0:
                out.append(
                    {
                        "label": str(s["rfilename"]),
                        "size": sz,
                        "backend_hint": "litert",
                        "files": [{"rfilename": str(s["rfilename"]), "size": sz}],
                    }
                )
        if out:
            return out

    safes = [s for s in siblings if str(s.get("rfilename") or "").lower().endswith(".safetensors")]
    if safes:
        tot = sum(_hf_file_size(s) for s in safes)
        if tot > 0:
            return [
                {
                    "label": f"safetensors ({len(safes)} archivos)",
                    "size": tot,
                    "backend_hint": "tabby",
                    "files": [{"rfilename": str(s["rfilename"]), "size": _hf_file_size(s)} for s in siblings],
                }
            ]
    return []


def _hf_sibling_variant_sizes(siblings: list[dict[str, Any]]) -> list[tuple[str, int]]:
    return [(str(v["label"]), int(v["size"])) for v in _hf_sibling_variants(siblings)]


def _pick_recommended_hf_variant(variants: list[tuple[str, int]]) -> tuple[str, int]:
    for pref in ("q4_k_m", "q4_k_p", "q4_k_s", "iq4_xs", "q4_0", "q4_k", "q3_k_m", "q2_k"):
        for label, size in variants:
            if pref in label.lower():
                return label, size
    return min(variants, key=lambda t: t[1])


def _pick_recommended_hf_detail(variants: list[dict[str, Any]]) -> dict[str, Any]:
    for pref in ("q4_k_m", "q4_k_p", "q4_k_s", "iq4_xs", "q4_0", "q4_k", "q3_k_m", "q2_k"):
        for v in variants:
            if pref in str(v.get("label") or "").lower():
                return v
    return min(variants, key=lambda v: int(v.get("size") or 0))


def _enrich_hf_repo_summary(
    cfg: ManagerConfig,
    summary: HFRepoSummary,
    vram_total_mb: int,
    ram_total_mb: int,
    disk_free_bytes: int = 0,
) -> None:
    """Completa tamaño/encaje y verifica el formato del repo (best-effort)."""
    try:
        repo = urllib.parse.quote(summary.repo_id.strip(), safe="/")
        detail = _http_get_json(f"{cfg.hf_api_base}/models/{repo}?blobs=true", timeout=10)
    except Exception:
        return
    if not isinstance(detail, dict):
        return
    siblings = [s for s in (detail.get("siblings") or []) if isinstance(s, dict) and s.get("rfilename")]
    variants = _hf_sibling_variants(siblings)
    if not variants:
        return
    best = min(variants, key=lambda v: int(v["size"]))
    best_size = int(best["size"])
    rec = _pick_recommended_hf_detail(variants)
    fit_lvl, fit_lbl, fit_h = classify_fit(best_size, vram_total_mb, ram_total_mb)
    summary.size_bytes = best_size
    summary.variant_count = len(variants)
    summary.best_variant_label = str(best["label"])
    summary.recommended_variant_label = str(rec["label"])
    summary.recommended_variant_bytes = int(rec["size"])
    summary.fit_level = fit_lvl
    summary.fit_label = fit_lbl
    summary.fit_hint = fit_h
    summary.engines = compatible_engines_for_backend(str(best["backend_hint"]))
    summary.quantization = infer_quantization_from_name(str(best["label"]))
    verified, arch, note = _verify_hf_variant_files(
        cfg,
        summary.repo_id,
        "main",
        str(best["backend_hint"]),
        str(best["label"]),
        list(best["files"]),
        best_size,
    )
    summary.format_verified = verified
    summary.architecture = arch
    summary.verification_note = note
    fits_disk = disk_free_bytes <= 0 or best_size <= disk_free_bytes
    summary.runnable = bool(verified and summary.engines and fits_disk)


def search_hf_models(
    cfg: ManagerConfig,
    query: str = "",
    *,
    format_filter: str = "gguf",  # gguf | exl3 | all
    sort: str = "downloads",
    limit: int = 30,
    system_status: dict[str, Any] | None = None,
    enrich: bool = True,
) -> list[HFRepoSummary]:
    """Busca repositorios de modelos en Hugging Face Hub sin requerir dependencias externas."""
    q = query.strip()
    params: dict[str, str] = {"sort": sort, "direction": "-1", "limit": str(limit)}

    if format_filter == "gguf":
        params["filter"] = "gguf"
        if q:
            params["search"] = q
    elif format_filter == "exl3":
        params["search"] = f"{q} exl3".strip() if "exl" not in q.lower() else q
    else:
        params["pipeline_tag"] = "text-generation"
        if q:
            params["search"] = q

    url = f"{cfg.hf_api_base}/models?{urllib.parse.urlencode(params)}"
    items = _http_get_json(url, timeout=15)
    results: list[HFRepoSummary] = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        rid = str(it.get("id") or "")
        if not rid:
            continue
        tags = [str(t) for t in (it.get("tags") or [])]
        low_id = rid.lower()
        fmt = "GGUF" if ("gguf" in tags or "gguf" in low_id) else ("EXL3/EXL2" if ("exl3" in low_id or "exl2" in low_id or "exllamav" in " ".join(tags).lower()) else "HF")
        gated_raw = it.get("gated")
        if isinstance(gated_raw, bool):
            gated = gated_raw
        else:
            gated = str(gated_raw or "").strip().lower() not in ("", "false", "no", "none")
        license_name = ""
        for tag in tags:
            if tag.lower().startswith("license:"):
                license_name = tag.split(":", 1)[1]
                break
        results.append(
            HFRepoSummary(
                repo_id=rid,
                author=rid.split("/", 1)[0] if "/" in rid else "",
                downloads=int(it.get("downloads") or 0),
                likes=int(it.get("likes") or 0),
                last_modified=str(it.get("lastModified") or "")[:10],
                tags=tags,
                pipeline_tag=str(it.get("pipeline_tag") or ""),
                format_hint=fmt,
                gated=gated,
                license=license_name,
            )
        )

    if enrich and results:
        vram_total_mb = int((system_status or {}).get("vram_total_mb") or 8188)
        ram_total_mb = int((system_status or {}).get("ram_total_mb") or 15816)
        disk_free_bytes = int((system_status or {}).get("disk_free_bytes") or 0)
        try:
            from concurrent.futures import ThreadPoolExecutor

            workers = min(8, max(1, len(results)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(
                    pool.map(
                        lambda r: _enrich_hf_repo_summary(
                            cfg, r, vram_total_mb, ram_total_mb, disk_free_bytes
                        ),
                        results,
                    )
                )
        except Exception:
            pass
    return results


def _hf_file_size(sib: dict[str, Any]) -> int:
    if isinstance(sib.get("size"), int):
        return sib["size"]
    lfs = sib.get("lfs")
    if isinstance(lfs, dict) and isinstance(lfs.get("size"), int):
        return lfs["size"]
    return 0


def inspect_hf_repo(
    cfg: ManagerConfig,
    repo_id: str,
    *,
    system_status: dict[str, Any] | None = None,
) -> list[HFDownloadVariant]:
    """Inspecciona archivos, cuantizaciones y ramas de un repositorio de Hugging Face."""
    vram_total_mb = int((system_status or {}).get("vram_total_mb") or 8188)
    ram_total_mb = int((system_status or {}).get("ram_total_mb") or 15816)
    repo = urllib.parse.quote(repo_id.strip(), safe="/")
    info = _http_get_json(f"{cfg.hf_api_base}/models/{repo}?blobs=true", timeout=15)
    siblings = [s for s in (info.get("siblings") or []) if isinstance(s, dict) and s.get("rfilename")]

    ggufs = [s for s in siblings if str(s["rfilename"]).lower().endswith(".gguf")]
    literts = [s for s in siblings if str(s["rfilename"]).lower().endswith(".litertlm")]

    variants: list[HFDownloadVariant] = []

    if ggufs:
        mmproj_files = [
            {"rfilename": str(s["rfilename"]), "size": _hf_file_size(s)}
            for s in ggufs
            if "mmproj" in str(s["rfilename"]).lower()
        ]
        shard_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        singles: list[dict[str, Any]] = []

        for s in ggufs:
            rf = str(s["rfilename"])
            if "mmproj" in rf.lower():
                continue
            fname = Path(rf).name
            sz = _hf_file_size(s)
            m = SHARD_RE.match(fname)
            if m:
                group_key = str(Path(rf).parent / m.group("stem")) if "/" in rf else m.group("stem")
                shard_groups[group_key].append({"rfilename": rf, "size": sz, "idx": int(m.group("idx"))})
            else:
                singles.append({"rfilename": rf, "size": sz})

        for gname, flist in sorted(shard_groups.items()):
            flist.sort(key=lambda x: x["idx"])
            tot = sum(f["size"] for f in flist)
            fit_lvl, fit_lbl, fit_h = classify_fit(tot, vram_total_mb, ram_total_mb)
            variants.append(
                HFDownloadVariant(
                    label=f"{gname} ({len(flist)} partes)",
                    backend_hint="bmoe",
                    total_bytes=tot,
                    files=flist,
                    mmproj_files=mmproj_files,
                    branch="main",
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )

        for f in sorted(singles, key=lambda x: x["rfilename"]):
            tot = f["size"]
            fit_lvl, fit_lbl, fit_h = classify_fit(tot, vram_total_mb, ram_total_mb)
            variants.append(
                HFDownloadVariant(
                    label=f["rfilename"],
                    backend_hint="bmoe",
                    total_bytes=tot,
                    files=[f],
                    mmproj_files=mmproj_files,
                    branch="main",
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )
        return _apply_hf_variant_metadata(cfg, repo_id, variants)

    if literts:
        for s in sorted(literts, key=lambda x: str(x["rfilename"])):
            sz = _hf_file_size(s)
            fit_lvl, fit_lbl, fit_h = classify_fit(sz, vram_total_mb, ram_total_mb)
            variants.append(
                HFDownloadVariant(
                    label=str(s["rfilename"]),
                    backend_hint="litert",
                    total_bytes=sz,
                    files=[{"rfilename": str(s["rfilename"]), "size": sz}],
                    branch="main",
                    fit_level=fit_lvl,
                    fit_label=fit_lbl,
                    fit_hint=fit_h,
                )
            )
        return _apply_hf_variant_metadata(cfg, repo_id, variants)

    # Comprobar ramas EXL3 / EXL2 / safetensors
    branches = ["main"]
    try:
        refs = _http_get_json(f"{cfg.hf_api_base}/models/{repo}/refs", timeout=15)
        bnames = [str(b.get("name")) for b in (refs.get("branches") or []) if b.get("name")]
        if bnames:
            branches = bnames
    except Exception:
        pass

    for b in branches:
        try:
            b_esc = urllib.parse.quote(b, safe="")
            binfo = info if b == "main" else _http_get_json(f"{cfg.hf_api_base}/models/{repo}/revision/{b_esc}?blobs=true", timeout=15)
            bsibs = [s for s in (binfo.get("siblings") or []) if isinstance(s, dict) and s.get("rfilename")]
        except Exception:
            continue
        has_weights = any(str(s["rfilename"]).endswith(".safetensors") for s in bsibs)
        if not has_weights:
            continue
        tot = sum(_hf_file_size(s) for s in bsibs)
        fit_lvl, fit_lbl, fit_h = classify_fit(tot, vram_total_mb, ram_total_mb)
        flist = [{"rfilename": str(s["rfilename"]), "size": _hf_file_size(s)} for s in bsibs]
        variants.append(
            HFDownloadVariant(
                label=f"Rama @{b} ({len(flist)} archivos EXL3/safetensors)",
                backend_hint="tabby",
                total_bytes=tot,
                files=flist,
                branch=b,
                fit_level=fit_lvl,
                fit_label=fit_lbl,
                fit_hint=fit_h,
            )
        )
    return _apply_hf_variant_metadata(cfg, repo_id, variants)

def build_hf_download_specs(
    cfg: ManagerConfig,
    repo_id: str,
    variant: HFDownloadVariant,
    *,
    target_backend: str = "bmoe",
    include_mmproj: bool = True,
) -> list[DownloadFileSpec]:
    """Construye las rutas locales y URLs de descarga para una variante de Hugging Face."""
    engines = list(variant.engines) or compatible_engines_for_backend(variant.backend_hint)
    if target_backend not in engines:
        raise ValueError(
            f"El motor '{target_backend}' no puede ejecutar esta variante "
            f"(motores compatibles: {', '.join(engines) or 'ninguno'})."
        )
    repo_clean = repo_id.strip()
    branch_q = urllib.parse.quote(variant.branch or "main", safe="")
    specs: list[DownloadFileSpec] = []

    if target_backend == "tabby":
        base_name = repo_clean.split("/")[-1]
        folder_name = base_name if variant.branch in ("", "main") else f"{base_name}-{variant.branch}"
        dest_dir = cfg.tabby_models_dir / folder_name
        for f in variant.files:
            rf = str(f["rfilename"])
            specs.append(
                DownloadFileSpec(
                    name=f"{folder_name}/{rf}",
                    url=f"{cfg.hf_hub_base}/{repo_clean}/resolve/{branch_q}/{rf}",
                    dest_path=dest_dir / rf,
                    expected_bytes=int(f.get("size") or 0),
                )
            )
        return specs

    if target_backend == "litert":
        dest_dir = cfg.litert_models_dir
    elif target_backend == "llama":
        dest_dir = cfg.llama_models_dir
    else:
        dest_dir = cfg.bmoe_models_dir

    for f in variant.files:
        rf = str(f["rfilename"])
        bname = Path(rf).name
        specs.append(
            DownloadFileSpec(
                name=bname,
                url=f"{cfg.hf_hub_base}/{repo_clean}/resolve/{branch_q}/{rf}",
                dest_path=dest_dir / bname,
                expected_bytes=int(f.get("size") or 0),
            )
        )

    if include_mmproj and variant.mmproj_files:
        # Preferir BF16 / F16 / Q8_0
        chosen = None
        for pref in ("bf16", "f16", "q8_0", ""):
            chosen = next((m for m in variant.mmproj_files if pref in str(m["rfilename"]).lower()), None)
            if chosen:
                break
        if chosen:
            rf = str(chosen["rfilename"])
            bname = Path(rf).name
            mm_dir = cfg.bmoe_mmproj_dir if target_backend == "bmoe" else dest_dir
            specs.append(
                DownloadFileSpec(
                    name=bname,
                    url=f"{cfg.hf_hub_base}/{repo_clean}/resolve/{branch_q}/{rf}",
                    dest_path=mm_dir / bname,
                    expected_bytes=int(chosen.get("size") or 0),
                )
            )

    return specs


def download_history_path(cfg: ManagerConfig) -> Path:
    env_path = os.environ.get("ASISTENTEIACODE_DOWNLOAD_HISTORY_FILE")
    if env_path:
        return Path(env_path)
    configured = getattr(cfg, "download_history_file", None)
    if configured:
        return Path(configured)
    return Path.home() / ".config/asistenteiacode/download_history.json"


def _serialize_download_job(job: DownloadJob) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "title": job.title,
        "target_backend": job.target_backend,
        "status": job.status,
        "downloaded_bytes": job.downloaded_bytes,
        "total_bytes": job.total_bytes,
        "speed_bps": job.speed_bps,
        "eta_seconds": job.eta_seconds,
        "current_file": job.current_file,
        "error": job.error,
        "result_path": job.result_path,
        "cancel_requested": job.cancel_requested,
        "files": [
            {
                "name": f.name,
                "url": f.url,
                "dest_path": str(f.dest_path),
                "expected_bytes": f.expected_bytes,
                "expected_sha256": f.expected_sha256,
            }
            for f in job.files
        ],
    }


def _deserialize_download_job(data: Any) -> DownloadJob | None:
    if not isinstance(data, dict):
        return None
    files: list[DownloadFileSpec] = []
    for raw in data.get("files") or []:
        if not isinstance(raw, dict):
            continue
        name = raw.get("name")
        url = raw.get("url")
        dest = raw.get("dest_path")
        if not name or not url or not dest:
            continue
        try:
            files.append(
                DownloadFileSpec(
                    name=str(name),
                    url=str(url),
                    dest_path=Path(str(dest)),
                    expected_bytes=int(raw.get("expected_bytes") or 0),
                    expected_sha256=str(raw.get("expected_sha256") or ""),
                )
            )
        except (TypeError, ValueError):
            continue
    job_id = str(data.get("job_id") or "").strip()
    if not job_id or not files:
        return None
    status = str(data.get("status") or "done")
    if status in ("queued", "downloading", "verifying"):
        # Una descarga activa que quedó guardada al cerrar la app se marca como interrumpida.
        status = "interrupted"
        error = "Interrumpida (la última sesión se cerró antes de terminar)"
        speed_bps = 0.0
        eta_seconds = None
    else:
        error = str(data.get("error") or "")
        try:
            speed_bps = float(data.get("speed_bps") or 0.0)
        except (TypeError, ValueError):
            speed_bps = 0.0
        raw_eta = data.get("eta_seconds")
        eta_seconds = float(raw_eta) if isinstance(raw_eta, (int, float)) else None
    try:
        return DownloadJob(
            job_id=job_id,
            title=str(data.get("title") or job_id),
            target_backend=str(data.get("target_backend") or "bmoe"),
            files=files,
            status=status,
            downloaded_bytes=int(data.get("downloaded_bytes") or 0),
            total_bytes=int(data.get("total_bytes") or 0),
            speed_bps=speed_bps,
            eta_seconds=eta_seconds,
            current_file=str(data.get("current_file") or ""),
            error=error,
            result_path=str(data.get("result_path") or ""),
            cancel_requested=False,
        )
    except (TypeError, ValueError):
        return None


class DownloadManager:
    """Gestor de descargas con .part reanudable, historial persistente, cancelación y reintento."""

    MAX_HISTORY = 40

    def __init__(self, on_update: Callable[[], None] | None = None, history_file: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._jobs: dict[str, DownloadJob] = {}
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._on_update = on_update
        self._seq = 0
        self._history_file = Path(history_file) if history_file else None
        if self._history_file is not None:
            self._load_history()

    def _load_history(self) -> None:
        if self._history_file is None or not self._history_file.is_file():
            return
        try:
            raw = json.loads(self._history_file.read_text(encoding="utf-8"))
        except Exception:
            return
        items = raw.get("jobs") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return
        loaded: list[DownloadJob] = []
        for item in items:
            job = _deserialize_download_job(item)
            if job is not None:
                loaded.append(job)
        if not loaded:
            return
        with self._lock:
            for job in loaded[-self.MAX_HISTORY :]:
                self._jobs[job.job_id] = job
        self._persist()

    def _persist(self) -> None:
        if self._history_file is None:
            return
        try:
            with self._lock:
                jobs = list(self._jobs.values())
                trimmed = jobs[-self.MAX_HISTORY :]
                if len(jobs) > self.MAX_HISTORY:
                    keep = {j.job_id for j in trimmed}
                    for jid in list(self._jobs.keys()):
                        if jid not in keep:
                            self._jobs.pop(jid, None)
            payload = {"version": 1, "jobs": [_serialize_download_job(j) for j in trimmed]}
            text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            with self._io_lock:
                self._history_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._history_file.with_name(self._history_file.name + ".tmp")
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, self._history_file)
        except Exception:
            pass

    def list_jobs(self) -> list[DownloadJob]:
        with self._lock:
            return [dataclasses.replace(j) for j in self._jobs.values()]

    def start_download(self, title: str, target_backend: str, files: list[DownloadFileSpec]) -> DownloadJob:
        with self._lock:
            self._seq += 1
            job_id = f"dl-{int(time.time())}-{self._seq}"
            total = sum(max(0, f.expected_bytes) for f in files)
            job = DownloadJob(
                job_id=job_id,
                title=title,
                target_backend=target_backend,
                files=files,
                status="downloading",
                total_bytes=total,
            )
            self._jobs[job_id] = job
        self._persist()
        t = threading.Thread(target=self._run_job, args=(job_id,), daemon=True)
        t.start()
        self._notify()
        return job

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status not in ("queued", "downloading", "verifying"):
                return
            job.cancel_requested = True
            proc = self._procs.get(job_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        self._notify()

    def cancel_all(self) -> int:
        with self._lock:
            active = [jid for jid, j in self._jobs.items() if j.status in ("queued", "downloading", "verifying")]
            for jid in active:
                job = self._jobs[jid]
                job.cancel_requested = True
                proc = self._procs.get(jid)
                if proc and proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
        if active:
            self._notify()
        return len(active)

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status in ("queued", "downloading", "verifying"):
                return False
            self._jobs.pop(job_id, None)
        self._persist()
        self._notify()
        return True

    def clear_finished(self) -> int:
        with self._lock:
            finished = [
                jid
                for jid, j in self._jobs.items()
                if j.status in ("done", "error", "cancelled", "interrupted")
            ]
            for jid in finished:
                self._jobs.pop(jid, None)
        if finished:
            self._persist()
            self._notify()
        return len(finished)

    def retry_job(self, job_id: str) -> DownloadJob | None:
        with self._lock:
            old = self._jobs.get(job_id)
            if not old or old.status in ("queued", "downloading", "verifying"):
                return None
            title = old.title
            backend = old.target_backend
            files = list(old.files)
            self._jobs.pop(job_id, None)
        self._persist()
        return self.start_download(title, backend, files)

    def _notify(self) -> None:
        if self._on_update:
            try:
                self._on_update()
            except Exception:
                pass

    def _probe_remote_size(self, url: str) -> int:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                cl = resp.headers.get("Content-Length")
                return int(cl) if cl and cl.isdigit() else 0
        except Exception:
            return 0

    def _verify_sha256(self, path: Path, expected: str) -> bool:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(4 * MIB)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest().lower() == expected.lower()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            files = list(job.files)

        completed_bytes = 0
        current_part: Path | None = None
        try:
            # Completar tamaños desconocidos antes de descargar si es posible
            for f in files:
                if f.expected_bytes <= 0:
                    f.expected_bytes = self._probe_remote_size(f.url)
            with self._lock:
                job.total_bytes = sum(max(0, f.expected_bytes) for f in files)

            for idx, f in enumerate(files):
                if job.cancel_requested:
                    raise InterruptedError("Descarga cancelada por el usuario.")

                f.dest_path.parent.mkdir(parents=True, exist_ok=True)
                if f.dest_path.is_file() and f.expected_bytes > 0 and f.dest_path.stat().st_size == f.expected_bytes:
                    completed_bytes += f.expected_bytes
                    with self._lock:
                        job.downloaded_bytes = completed_bytes
                        if idx == 0:
                            job.result_path = str(f.dest_path)
                    continue

                part_path = Path(f"{f.dest_path}.part")
                current_part = part_path
                initial_part_bytes = part_path.stat().st_size if part_path.is_file() else 0
                if f.expected_bytes > 0 and initial_part_bytes > f.expected_bytes:
                    part_path.unlink(missing_ok=True)
                    initial_part_bytes = 0

                with self._lock:
                    job.current_file = f.name

                cmd = [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--retry",
                    "3",
                    "-C",
                    "-",
                    "-o",
                    str(part_path),
                    f.url,
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with self._lock:
                    self._procs[job_id] = proc

                t0 = time.monotonic()
                prev_bytes = initial_part_bytes
                prev_t = t0

                while proc.poll() is None:
                    if job.cancel_requested:
                        try:
                            proc.terminate()
                            proc.wait(timeout=3)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        raise InterruptedError("Descarga cancelada por el usuario.")
                    cur = part_path.stat().st_size if part_path.is_file() else 0
                    now = time.monotonic()
                    dt = max(0.1, now - prev_t)
                    inst_speed = max(0.0, (cur - prev_bytes) / dt)
                    prev_bytes = cur
                    prev_t = now
                    with self._lock:
                        job.downloaded_bytes = completed_bytes + cur
                        job.speed_bps = inst_speed if inst_speed > 0 else job.speed_bps
                        if job.total_bytes > 0 and job.speed_bps > 1024:
                            rem = max(0, job.total_bytes - job.downloaded_bytes)
                            job.eta_seconds = rem / job.speed_bps
                        else:
                            job.eta_seconds = None
                    self._notify()
                    time.sleep(0.35)

                rc = proc.wait()
                stderr_txt = (proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else "")
                if job.cancel_requested:
                    raise InterruptedError("Descarga cancelada por el usuario.")
                if rc != 0:
                    raise RuntimeError(stderr_txt or f"curl falló con código {rc} al descargar {f.name}")

                if f.expected_sha256:
                    with self._lock:
                        job.status = "verifying"
                    self._notify()
                    if not self._verify_sha256(part_path, f.expected_sha256):
                        try:
                            part_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        current_part = None
                        raise RuntimeError(f"Checksum SHA-256 inválido en {f.name}")
                    with self._lock:
                        job.status = "downloading"

                os.replace(part_path, f.dest_path)
                current_part = None
                final_sz = f.dest_path.stat().st_size
                completed_bytes += final_sz
                with self._lock:
                    job.downloaded_bytes = completed_bytes
                    if idx == 0:
                        job.result_path = str(f.dest_path)
                self._notify()

            with self._lock:
                job.status = "done"
                job.eta_seconds = 0.0
                if not job.result_path and files:
                    job.result_path = str(files[0].dest_path)
        except InterruptedError as exc:
            # Al cancelar, borrar el .part en curso para no dejar basura ocupando disco.
            if current_part is not None:
                try:
                    current_part.unlink(missing_ok=True)
                except OSError:
                    pass
            with self._lock:
                job.status = "cancelled"
                job.error = str(exc)
                job.speed_bps = 0.0
                job.eta_seconds = None
        except Exception as exc:
            with self._lock:
                job.status = "error"
                job.error = str(exc)
                job.speed_bps = 0.0
                job.eta_seconds = None
        finally:
            with self._lock:
                self._procs.pop(job_id, None)
            self._persist()
            self._notify()


def build_start_command(
    cfg: ManagerConfig,
    *,
    model_target: str,
    backend: str,
    ctx: int,
    cache: str,
    effort: str,
    vision: bool,
    sync_dsh: bool,
    sync_opencode: bool,
    ram_reserve_gib: str = "",
    stop_asistente: bool = False,
    opencode_default: bool = False,
) -> list[str]:
    """Construye la invocación exacta de asistenteiacode start para cualquier modelo local o preset."""
    cmd = [str(cfg.cli_bin), "start", model_target, "--engine", backend]
    if ctx > 0:
        cmd.extend(["--ctx", str(ctx)])
    if cache:
        cmd.extend(["--cache", cache])
    if effort:
        cmd.extend(["--effort", effort])
    cmd.append("--vision" if vision else "--no-vision")
    if backend == "strata" and ram_reserve_gib:
        cmd.extend(["--ram-reserve", ram_reserve_gib])
    if stop_asistente:
        cmd.append("--stop-asistente")
    if sync_dsh:
        cmd.append("--dsh")
    if sync_opencode:
        cmd.append("--opencode-default" if opencode_default else "--opencode")
    return cmd


def stop_server(cfg: ManagerConfig) -> tuple[bool, str]:
    """Detiene el servidor activo con asistenteiacode stop."""
    proc = subprocess.run([str(cfg.cli_bin), "stop"], capture_output=True, text=True, timeout=20)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return (proc.returncode == 0, out)


def start_model_sync(
    cfg: ManagerConfig,
    *,
    model_target: str,
    backend: str,
    ctx: int,
    cache: str,
    effort: str,
    vision: bool,
    sync_dsh: bool,
    sync_opencode: bool,
    extra_dirs: list[Path] | None = None,
    stop_asistente: bool = True,
    opencode_default: bool = True,
) -> tuple[bool, str]:
    """Ejecuta asistenteiacode start asegurando modelo único y sincronización con DSH/OpenCode."""
    env = os.environ.copy()
    if extra_dirs:
        cur_extra = env.get("ASISTENTEIACODE_EXTRA_GGUF_DIRS") or ":".join(str(d) for d in cfg.extra_gguf_dirs)
        parts = [p for p in cur_extra.split(":") if p]
        for d in extra_dirs:
            ds = str(d)
            if ds not in parts:
                parts.append(ds)
        env["ASISTENTEIACODE_EXTRA_GGUF_DIRS"] = ":".join(parts)
        cur_litert = env.get("EXTRA_LITERT_DIRS", "")
        lparts = [p for p in cur_litert.split(":") if p]
        for d in extra_dirs:
            ds = str(d)
            if ds not in lparts:
                lparts.append(ds)
        env["EXTRA_LITERT_DIRS"] = ":".join(lparts)

    cmd = build_start_command(
        cfg,
        model_target=model_target,
        backend=backend,
        ctx=ctx,
        cache=cache,
        effort=effort,
        vision=vision,
        sync_dsh=sync_dsh,
        sync_opencode=sync_opencode,
        stop_asistente=stop_asistente,
        opencode_default=opencode_default,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=360)
    clean_out = re.sub(r"\x1B\[[0-9;]*[A-Za-z]", "", proc.stdout + "\n" + proc.stderr).strip()
    return (proc.returncode == 0, clean_out)


def _active_served_id_for_clients(cfg: ManagerConfig) -> str:
    st = read_active_state(cfg)
    host = st.get("ACTIVE_HOST") or cfg.host
    port = int(st["ACTIVE_PORT"]) if (st.get("ACTIVE_PORT") or "").isdigit() else cfg.port
    if is_server_running(host, port):
        live = fetch_served_model_id(host, port)
        if live:
            return live
    served = st.get("ACTIVE_SERVED_MODEL") or st.get("ACTIVE_MODEL") or ""
    if st.get("ACTIVE_BACKEND") == "strata" and served == st.get("ACTIVE_MODEL") and served:
        low = served.lower()
        return low.replace(":", "-")
    return served


def _client_env() -> dict[str, str]:
    home = Path.home()
    env = os.environ.copy()
    env["PATH"] = f"{home / '.local/share/mise/shims'}:{home / '.local/bin'}:{env.get('PATH', '')}"
    return env


def launch_dsh_profile(
    cfg: ManagerConfig,
    profile: str = "web",
    project_dir: str | None = None,
    *,
    restart_if_different_profile: bool = True,
) -> tuple[bool, str]:
    """Sincroniza ~/.dsh/settings.yaml con el modelo activo y abre el perfil DSH elegido sin pisar :5050."""
    env = _client_env()
    st = read_active_state(cfg)
    vis_flag = "--vision" if st.get("ACTIVE_VISION") == "yes" else "--no-vision"
    subprocess.run([str(cfg.cli_bin), "dsh", "sync", "--quiet", vis_flag], env=env, capture_output=True, timeout=15)

    # Si :3080 está sirviendo otro perfil distinto al solicitado, reiniciarlo limpiamente para abrir el perfil pedido
    if restart_if_different_profile:
        try:
            ps = subprocess.run(["pgrep", "-af", r"(^|/)dsh[[:space:]]"], capture_output=True, text=True, timeout=5)
            lines = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
            other_pids: list[int] = []
            for ln in lines:
                pid_s, _, cmdline = ln.partition(" ")
                if not pid_s.isdigit():
                    continue
                if profile == "web":
                    matches_req = (" dsh web" in f" {cmdline}" or "--profile web" in cmdline)
                else:
                    matches_req = (f"--profile {profile}" in cmdline)
                if not matches_req:
                    other_pids.append(int(pid_s))
            if other_pids:
                for p in other_pids:
                    try:
                        os.kill(p, 15)
                    except OSError:
                        pass
                time.sleep(0.8)
        except Exception:
            pass

    home = Path.home()
    cmd: list[str]
    if profile == "android-studio":
        exe = shutil.which("dsh-android", path=env["PATH"]) or str(home / ".local/bin/dsh-android")
        if not Path(exe).exists():
            return False, f"No se encontró {exe}"
        cmd = [exe, "--no-emu", "--no-llm", "--webapp"]
    elif profile == "game-studio":
        exe = shutil.which("game-studio", path=env["PATH"]) or str(home / ".local/bin/game-studio")
        if not Path(exe).exists():
            return False, f"No se encontró {exe}"
        cmd = [exe, "--external-llm", "--webapp"]
        if project_dir and Path(project_dir).is_dir():
            cmd.extend(["--project", project_dir])
    elif profile == "cad-studio":
        exe = shutil.which("cad-studio", path=env["PATH"]) or str(home / ".local/bin/cad-studio")
        if not Path(exe).exists():
            return False, f"No se encontró {exe}"
        cmd = [exe, "--external-llm", "--webapp"]
        if project_dir and Path(project_dir).is_dir():
            cmd.extend(["--project", project_dir])
    else:
        exe = shutil.which("deepseek-harness", path=env["PATH"]) or str(home / ".local/bin/deepseek-harness")
        if not Path(exe).exists():
            return False, f"No se encontró {exe}"
        cmd = [exe]

    cwd = project_dir if (project_dir and Path(project_dir).is_dir()) else str(home)
    subprocess.Popen(cmd, env=env, cwd=cwd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True, f"Abriendo DeepSeek Harness ({profile}) con el modelo activo..."


def launch_opencode_client(
    cfg: ManagerConfig,
    mode: str = "mini",
    project_dir: str | None = None,
) -> tuple[bool, str]:
    """Sincroniza OpenCode fijando el modelo activo por defecto y abre Terminal Mini/TUI o Desktop."""
    env = _client_env()
    try:
        subprocess.run(
            [str(cfg.cli_bin), "opencode", "sync", "--all", "--set-default", "--quiet"],
            env=env,
            capture_output=True,
            timeout=12,
        )
    except subprocess.TimeoutExpired:
        # La sincronización del JSON ya pudo completarse aunque el reload del servicio se bloqueé.
        pass
    except Exception:
        pass

    model_id = _active_served_id_for_clients(cfg)
    model_spec = f"asistenteiacode/{model_id}" if model_id else ""
    cwd = project_dir if (project_dir and Path(project_dir).is_dir()) else str(Path.home())

    if mode == "desktop":
        oc_desktop = shutil.which("opencode-desktop", path=env["PATH"]) or shutil.which("OpenCode", path=env["PATH"])
        if not oc_desktop:
            return False, "No se encontró opencode-desktop en el sistema."
        if env.get("WAYLAND_DISPLAY") and "ELECTRON_OZONE_PLATFORM_HINT" not in env:
            env["ELECTRON_OZONE_PLATFORM_HINT"] = "auto"
        flags = ["--disable-gpu"] if env.get("ASISTENTEIACODE_DESKTOP_GPU", "0") != "1" else []
        try:
            subprocess.Popen(
                [oc_desktop, *flags],
                env=env,
                cwd=cwd,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            return False, f"No se pudo lanzar OpenCode Desktop: {exc}"
        return True, f"Abriendo OpenCode Desktop ({model_spec or 'asistenteiacode'})..."

    oc_bin = shutil.which("opencode", path=env["PATH"])
    if not oc_bin:
        return False, "No se encontró el binario 'opencode' en PATH."
    term = shutil.which("alacritty", path=env["PATH"]) or shutil.which("kitty", path=env["PATH"]) or shutil.which("foot", path=env["PATH"])
    if not term:
        return False, "No se encontró terminal (alacritty/kitty/foot) para abrir OpenCode."

    oc_cmd = [oc_bin]
    # --standalone evita depender del servicio en segundo plano de OpenCode (que puede quedarse colgado).
    if env.get("ASISTENTEIACODE_OPENCODE_STANDALONE", "1") != "0":
        oc_cmd.append("--standalone")
    if mode == "mini":
        oc_cmd.append("mini")
        if model_spec:
            oc_cmd.extend(["-m", model_spec])
    elif mode == "run":
        oc_cmd.append("run")
        if model_spec:
            oc_cmd.extend(["-m", model_spec])
    elif mode != "tui":
        return False, f"Modo OpenCode desconocido: {mode}"
    if project_dir and Path(project_dir).is_dir():
        oc_cmd.append(project_dir)

    term_name = Path(term).name
    if term_name.startswith("alacritty"):
        term_cmd = [term, "-e", *oc_cmd]
    else:
        # kitty y foot aceptan el comando directamente (no necesitan -e).
        term_cmd = [term, *oc_cmd]

    try:
        proc = subprocess.Popen(
            term_cmd,
            env=env,
            cwd=cwd,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        return False, f"No se pudo lanzar el terminal: {exc}"
    time.sleep(0.35)
    early_rc = proc.poll()
    if early_rc is not None and early_rc != 0:
        return False, f"El terminal se cerró al iniciar (código {early_rc})."
    return True, f"Abriendo OpenCode ({mode}) -> {model_spec or 'modelo activo'}..."


def launch_external_client(client: str, cfg: ManagerConfig | None = None) -> tuple[bool, str]:
    """Compatibilidad directa para abrir DSH web o OpenCode desde la barra superior."""
    use_cfg = cfg or load_config()
    if client == "dsh":
        return launch_dsh_profile(use_cfg, profile="web")
    if client == "opencode":
        return launch_opencode_client(use_cfg, mode="mini")
    return False, f"Cliente desconocido: {client}"


def classify_fluency(decode_tps: float) -> tuple[str, str]:
    """Clasifica la fluidez de generación en tok/s para el badge visual de testing."""
    if decode_tps >= 30.0:
        return ("Muy fluido ⚡", "gpu")
    if decode_tps >= 12.0:
        return ("Fluido ✓", "hybrid")
    return ("Streaming lento", "nvme")


def stream_chat_completion(
    cfg: ManagerConfig,
    *,
    prompt: str,
    model_id: str = "",
    system_prompt: str = "",
    temperature: float = 0.6,
    max_tokens: int = 512,
    on_chunk: Callable[[str, str, dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    host: str | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """Envía un prompt en streaming SSE contra /v1/chat/completions y mide TTFT y tok/s."""
    st = read_active_state(cfg)
    use_host = host or st.get("ACTIVE_HOST") or cfg.host
    use_port = port or (int(st["ACTIVE_PORT"]) if (st.get("ACTIVE_PORT") or "").isdigit() else cfg.port)
    use_model = model_id or _active_served_id_for_clients(cfg) or "local-model"

    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps(
        {
            "model": use_model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"http://{use_host}:{use_port}/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer asistenteiacode-local",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )

    t0 = time.monotonic()
    first_tok_t: float | None = None
    chunk_count = 0
    reported_completion_tokens = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    in_inline_think = False
    pending_tag = ""
    cancelled = False

    def _split_inline_think(text: str) -> tuple[str, str]:
        nonlocal in_inline_think, pending_tag
        combined = pending_tag + text
        pending_tag = ""
        out_c: list[str] = []
        out_r: list[str] = []
        i = 0
        while i < len(combined):
            if not in_inline_think:
                idx = combined.find("<think>", i)
                if idx == -1:
                    # Evitar cortar una etiqueta parcial al final del chunk
                    if combined.endswith(("<", "<t", "<th", "<thi", "<thin", "<think")):
                        cut = combined.rfind("<")
                        out_c.append(combined[i:cut])
                        pending_tag = combined[cut:]
                    else:
                        out_c.append(combined[i:])
                    break
                out_c.append(combined[i:idx])
                in_inline_think = True
                i = idx + len("<think>")
            else:
                idx = combined.find("</think>", i)
                if idx == -1:
                    if combined.endswith(("<", "</", "</t", "</th", "</thi", "</thin", "</think")):
                        cut = combined.rfind("<")
                        out_r.append(combined[i:cut])
                        pending_tag = combined[cut:]
                    else:
                        out_r.append(combined[i:])
                    break
                out_r.append(combined[i:idx])
                in_inline_think = False
                i = idx + len("</think>")
        return "".join(out_c), "".join(out_r)

    def _build_stats(now: float, final: bool = False) -> dict[str, Any]:
        tot = max(0.001, now - t0)
        ttft = (first_tok_t - t0) if first_tok_t is not None else None
        toks = reported_completion_tokens if (final and reported_completion_tokens > 0) else chunk_count
        if ttft is not None and toks > 1 and (tot - ttft) > 0.02:
            tps = (toks - 1) / (tot - ttft)
        elif toks > 0:
            tps = toks / tot
        else:
            tps = 0.0
        fl_lbl, fl_lvl = classify_fluency(tps) if toks > 0 else ("Esperando...", "muted")
        return {
            "ttft_s": ttft,
            "total_s": tot,
            "tokens": toks,
            "decode_tps": tps,
            "fluency_label": fl_lbl,
            "fluency_level": fl_lvl,
            "cancelled": cancelled,
        }

    with urllib.request.urlopen(req, timeout=180) as resp:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                evt = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                reported_completion_tokens = usage["completion_tokens"]

            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}) if isinstance(choices[0], dict) else {}
            r_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_raw = delta.get("content") or ""
            c_delta, inline_r = _split_inline_think(c_raw) if c_raw else ("", "")
            r_full = f"{r_delta}{inline_r}"

            if c_delta or r_full:
                now = time.monotonic()
                if first_tok_t is None:
                    first_tok_t = now
                chunk_count += 1
                if c_delta:
                    content_parts.append(c_delta)
                if r_full:
                    reasoning_parts.append(r_full)
                if on_chunk:
                    on_chunk(c_delta, r_full, _build_stats(now))

    if pending_tag:
        if in_inline_think:
            reasoning_parts.append(pending_tag)
        else:
            content_parts.append(pending_tag)

    final_stats = _build_stats(time.monotonic(), final=True)
    final_stats["content"] = "".join(content_parts)
    final_stats["reasoning"] = "".join(reasoning_parts)
    return final_stats
