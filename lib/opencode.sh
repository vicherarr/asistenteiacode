#!/usr/bin/env bash
# Integración automática con opencode v2.2.6 (~/.config/opencode/opencode.json).

opencode_provider_configured() {
    [ -f "$OPENCODE_CONFIG" ] || return 1
    python3 - "$OPENCODE_CONFIG" <<'PY' >/dev/null 2>&1
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
sys.exit(0 if "asistenteiacode" in (d.get("providers") or {}) else 1)
PY
}

_collect_opencode_models_json() {
    local sync_all="$1"
    load_active_state
    local rows=() key meta be mref ctx cache vis tfmt split threads batch res lbe desc
    local seen="|"

    if [ -n "$ACTIVE_MODEL" ]; then
        local active_id="${ACTIVE_SERVED_MODEL:-$ACTIVE_MODEL}"
        if [ "$ACTIVE_BACKEND" = "strata" ] && [ "$active_id" = "$ACTIVE_MODEL" ]; then
            active_id="$(_strata_default_served_id "$ACTIVE_MODEL")"
        fi
        rows+=("${active_id}|${ACTIVE_PRESET}|${ACTIVE_CTX:-32768}|${ACTIVE_BACKEND}")
        seen="${seen}${active_id}|"
    fi

    if [ "$sync_all" = "1" ] || [ -z "$ACTIVE_MODEL" ]; then
        for key in $PRESET_KEYS; do
            meta="$(preset_meta "$key")" || continue
            IFS='|' read -r be mref ctx cache vis tfmt split threads batch res lbe desc <<<"$meta"
            local oc_id="$mref"
            case "$be" in
                tabby)  model_present_tabby "$mref" || continue ;;
                litert) model_present_litert "$mref" || continue ;;
                llama|bmoe) model_present_llama "$mref" || continue ;;
                strata)
                    model_present_strata "$mref" || continue
                    oc_id="$(_strata_default_served_id "$mref")"
                    ;;
                *) continue ;;
            esac
            case "$seen" in *"|${oc_id}|"*) continue ;; esac
            rows+=("${oc_id}|${key}|${ctx}|${be}")
            seen="${seen}${oc_id}|"
        done

        while IFS= read -r mref; do
            [ -n "$mref" ] || continue
            case "$seen" in *"|${mref}|"*) continue ;; esac
            rows+=("${mref}||8192|tabby")
            seen="${seen}${mref}|"
        done < <(list_tabby_models)

        while IFS= read -r mref; do
            [ -n "$mref" ] || continue
            case "$seen" in *"|${mref}|"*) continue ;; esac
            rows+=("${mref}||8192|litert")
            seen="${seen}${mref}|"
        done < <(list_litert_models)

        local gpath gbase gctx
        while IFS= read -r gpath; do
            [ -n "$gpath" ] || continue
            gbase="$(basename "$gpath")"
            case "$seen" in *"|${gbase}|"*) continue ;; esac
            gctx=65536
            local sz_gib
            sz_gib="$(stat -c %s "$gpath" 2>/dev/null | awk '{printf "%.1f", $1/1073741824}' || echo 0)"
            awk "BEGIN{exit !($sz_gib > 7.5)}" && gctx=32768
            rows+=("${gbase}||${gctx}|llama")
            seen="${seen}${gbase}|"
        done < <(list_llama_models)
    fi

    [ "${#rows[@]}" -gt 0 ] && printf '%s\n' "${rows[@]}"
}

opencode_reload_best_effort() {
    command -v opencode >/dev/null 2>&1 || return 0
    command -v timeout >/dev/null 2>&1 || return 0
    local status=""
    status="$(timeout 2 opencode service status 2>/dev/null || true)"
    case "${status,,}" in
        *running*|*active*|*started*)
            timeout 3 opencode reload >/dev/null 2>&1 || true
            ;;
    esac
    return 0
}

opencode_sync() {
    local sync_all=0 dry_run=0 quiet=0 set_default=0
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --all)         sync_all=1 ;;
            --dry-run)     dry_run=1 ;;
            --quiet)       quiet=1 ;;
            --set-default) set_default=1 ;;
            *) warn "Opción ignorada en opencode sync: $1" ;;
        esac
        shift
    done

    load_active_state
    local host="${ACTIVE_HOST:-$HOST}" port="${ACTIVE_PORT:-$PORT}"
    local rows_txt
    rows_txt="$(_collect_opencode_models_json "$sync_all")"

    if [ -z "$rows_txt" ]; then
        err "No se encontró ningún modelo descargado ni activo para registrar en OpenCode."
        return 1
    fi

    if [ "$dry_run" = "0" ]; then
        mkdir -p "$(dirname "$OPENCODE_CONFIG")"
        if [ -f "$OPENCODE_CONFIG" ]; then
            [ -f "${OPENCODE_CONFIG}.bak-asistenteiacode.orig" ] || cp "$OPENCODE_CONFIG" "${OPENCODE_CONFIG}.bak-asistenteiacode.orig"
            cp "$OPENCODE_CONFIG" "${OPENCODE_CONFIG}.bak-asistenteiacode"
        fi
    fi

    local active_id="${ACTIVE_SERVED_MODEL:-$ACTIVE_MODEL}"
    if [ "$ACTIVE_BACKEND" = "strata" ] && [ "$active_id" = "$ACTIVE_MODEL" ] && [ -n "$ACTIVE_MODEL" ]; then
        active_id="$(_strata_default_served_id "$ACTIVE_MODEL")"
    fi

    local out
    out="$(ROWS_TXT="$rows_txt" \
        REASONING_BUDGET_LOW="${REASONING_BUDGET_LOW:-1024}" \
        REASONING_BUDGET_HIGH="${REASONING_BUDGET_HIGH:-2048}" \
        REASONING_BUDGET_XHIGH="${REASONING_BUDGET_XHIGH:-4096}" \
        python3 - "$OPENCODE_CONFIG" "$host" "$port" "$dry_run" "$set_default" "$active_id" <<'PY'
import json, os, pathlib, sys

cfg_path = pathlib.Path(sys.argv[1])
host = sys.argv[2]
port = sys.argv[3]
dry_run = sys.argv[4] == "1"
set_default = sys.argv[5] == "1"
active_id = sys.argv[6]

b_low = int(os.environ.get("REASONING_BUDGET_LOW") or 1024)
b_high = int(os.environ.get("REASONING_BUDGET_HIGH") or 2048)
b_xhigh = int(os.environ.get("REASONING_BUDGET_XHIGH") or 4096)


def _cap_budget(budget: int, out_cap: int) -> int:
    if out_cap > 1024 and budget > out_cap - 1024:
        return out_cap - 1024
    return budget


def _build_variants(low_name: str, backend_name: str, out_cap: int) -> list[dict]:
    # En Strata reasoning_budget_tokens=0 significa ilimitado, por lo que nunca se fija en "off".
    if backend_name == "llama":
        off_entry = {"id": "off", "settings": {"reasoningEffort": "none"}, "body": {"reasoning_effort": "none"}}
    elif "qwen4" in low_name:
        off_entry = {"id": "off", "settings": {"reasoningEffort": "off"}, "body": {"reasoning_effort": "off"}}
    elif backend_name == "tabby" and "qwen3" in low_name:
        off_entry = {
            "id": "off",
            "settings": {"reasoningEffort": "none"},
            "body": {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}},
        }
    else:
        off_entry = {"id": "off", "settings": {"reasoningEffort": "none"}, "body": {"reasoning_effort": "none"}}

    extra_think = {"enable_thinking": True} if (backend_name == "tabby" and "qwen3" in low_name) else {}
    return [
        off_entry,
        {
            "id": "low",
            "settings": {"reasoningEffort": "low"},
            "body": {"reasoning_effort": "low", "reasoning_budget_tokens": _cap_budget(b_low, out_cap), **extra_think},
        },
        {
            "id": "high",
            "settings": {"reasoningEffort": "high"},
            "body": {"reasoning_effort": "high", "reasoning_budget_tokens": _cap_budget(b_high, out_cap), **extra_think},
        },
        {
            "id": "xhigh",
            "settings": {"reasoningEffort": "xhigh"},
            "body": {"reasoning_effort": "xhigh", "reasoning_budget_tokens": _cap_budget(b_xhigh, out_cap), **extra_think},
        },
    ]


if cfg_path.exists():
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
else:
    data = {"$schema": "https://opencode.ai/config.json"}

# Protege la caché KV monousuario evitando subagentes secundarios de fondo (título / resumen / compactación).
agent_cfg = data.setdefault("agent", {})
for agent_name in ("title", "summary"):
    entry_agent = agent_cfg.setdefault(agent_name, {})
    entry_agent.setdefault("disable", True)

compaction_cfg = data.setdefault("compaction", {})
compaction_cfg.setdefault("auto", True)
compaction_cfg.setdefault("background", False)

providers = data.setdefault("providers", {})
models = {}

for line in os.environ.get("ROWS_TXT", "").splitlines():
    line = line.strip()
    if not line:
        continue
    mref, preset, ctx_str, backend = (line.split("|") + ["", "", "32768", "tabby"])[:4]
    ctx = int(ctx_str) if ctx_str.isdigit() and int(ctx_str) > 0 else 4096
    low = mref.lower()
    tools = "deepseek-r1" not in low and "r1-distill" not in low
    reasoning_ok = (
        "inkling" not in low
        and ("qwen4" in low or "qwen3" in low or "deepseek-r1" in low or "r1-distill" in low or "lfm2" in low)
    )
    output_cap = max(4096, min(16384, ctx // 8)) if ctx >= 8192 else max(1024, ctx // 2)
    input_limit = max(1024, ctx - output_cap)

    caps = {
        "temperature": True,
        "tools": tools,
        "input": ["text"],
        "output": ["text"],
    }
    if reasoning_ok:
        caps["reasoning"] = {
            "supported": True,
            "effort": ["off", "low", "high", "xhigh"],
            "toggle": True,
        }

    label = f"{mref}" + (f" ({preset})" if preset else "") + f" [{backend}]"
    entry = {
        "name": label,
        "capabilities": caps,
        "limit": {
            "context": ctx,
            "input": input_limit,
            "output": output_cap,
        },
    }
    if reasoning_ok:
        entry["compatibility"] = {"reasoningField": "reasoning_content"}
        entry["variants"] = _build_variants(low, backend, output_cap)
    models[mref] = entry

providers["asistenteiacode"] = {
    "name": "AsistenteIA Code (local)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
        "baseURL": f"http://{host}:{port}/v1",
        "apiKey": "asistenteiacode-local",
        "timeout": 600000,
    },
    "models": models,
}

if set_default and models:
    chosen_id = active_id if active_id in models else next(iter(models))
    data["model"] = f"asistenteiacode/{chosen_id}"

rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
if dry_run:
    print(rendered)
else:
    cfg_path.write_text(rendered, encoding="utf-8")
    print("\n".join(models.keys()))
PY
)" || return 1

    if [ "$dry_run" = "1" ]; then
        printf '%s\n' "$out"
        return 0
    fi

    opencode_reload_best_effort

    if [ "$quiet" = "0" ]; then
        ok "OpenCode configurado en $OPENCODE_CONFIG (provider: asistenteiacode -> http://${host}:${port}/v1)"
        echo "Modelos registrados:"
        printf '%s\n' "$out" | while IFS= read -r m; do
            [ -n "$m" ] && echo "  - asistenteiacode/$m"
        done
        local first_model
        first_model="$(printf '%s\n' "$out" | head -n1)"
        if [ -n "$first_model" ]; then
            echo
            echo "Uso directo:"
            echo "  opencode mini -m asistenteiacode/$first_model"
            echo "  opencode run -m asistenteiacode/$first_model \"explica este repo\""
        fi
    fi
}

opencode_auto_sync_if_configured() {
    local force="${1:-0}"
    if [ "$force" = "1" ] || opencode_provider_configured; then
        opencode_sync --all --quiet || warn "No se pudo sincronizar opencode.json automáticamente."
    fi
}

opencode_status() {
    if [ ! -f "$OPENCODE_CONFIG" ]; then
        warn "No existe $OPENCODE_CONFIG"
        return 1
    fi
    python3 - "$OPENCODE_CONFIG" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
prov = (d.get("providers") or {}).get("asistenteiacode")
if not prov:
    print("Provider 'asistenteiacode': NO configurado en OpenCode.")
    sys.exit(1)
print("Provider 'asistenteiacode': CONFIGURADO")
print("  baseURL:", (prov.get("settings") or {}).get("baseURL"))
for mid, meta in (prov.get("models") or {}).items():
    lim = meta.get("limit") or {}
    caps = meta.get("capabilities") or {}
    reas = caps.get("reasoning")
    r_str = "on" if (isinstance(reas, dict) and reas.get("supported")) or reas is True else "off"
    print(f"  - asistenteiacode/{mid}  (ctx={lim.get('context')}, in={lim.get('input')}, out={lim.get('output')}, tools={caps.get('tools')}, reasoning={r_str})")
PY
}

opencode_remove() {
    if [ ! -f "$OPENCODE_CONFIG" ]; then
        warn "No existe $OPENCODE_CONFIG"
        return 0
    fi
    cp "$OPENCODE_CONFIG" "${OPENCODE_CONFIG}.bak-asistenteiacode"
    python3 - "$OPENCODE_CONFIG" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text(encoding="utf-8"))
provs = d.get("providers") or {}
if "asistenteiacode" in provs:
    del provs["asistenteiacode"]
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("removed")
else:
    print("absent")
PY
    opencode_reload_best_effort
    ok "Provider 'asistenteiacode' eliminado de $OPENCODE_CONFIG (backup en ${OPENCODE_CONFIG}.bak-asistenteiacode)"
}

find_opencode_desktop() {
    [ "${ASISTENTEIACODE_OPENCODE_DESKTOP_BIN:-}" = "none" ] && return 1
    local cand
    for cand in \
        "${ASISTENTEIACODE_OPENCODE_DESKTOP_BIN:-}" \
        "$(command -v opencode-desktop 2>/dev/null || true)" \
        "/usr/bin/opencode-desktop" \
        "$HOME/.local/bin/opencode-desktop" \
        "/opt/opencode-desktop/opencode-desktop"
    do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

_opencode_desktop_missing_msg() {
    err "No se encontró 'opencode-desktop' en este equipo (CachyOS)."
    echo "Instálalo desde los repositorios oficiales de CachyOS/Arch:" >&2
    echo "  sudo pacman -S cachyos-extra-v4/opencode-desktop" >&2
    echo "(Alternativa AUR más reciente: paru -S aur/opencode-desktop-bin)" >&2
    if [ -x "$HOME/.local/bin/opencode" ]; then
        echo "Nota: cachyos-extra-v4/opencode-desktop instala opencode 2.4.2 en /usr/bin/opencode;" >&2
        echo "si mantienes ~/.local/bin/opencode (v2.2.6) delante en PATH, conviene retirarlo o actualizarlo." >&2
    fi
}

opencode_launch() {
    local mode="$1" target="${2:-}"
    shift $(( $# >= 2 ? 2 : $# )) || true
    local project_dir="" extra_args=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --project)
                project_dir="${2:-}"
                shift $(( $# >= 2 ? 2 : 1 )) ;;
            --project=*)
                project_dir="${1#*=}"
                shift ;;
            *)
                extra_args+=("$1")
                shift ;;
        esac
    done
    [ -n "$project_dir" ] && [ -d "$project_dir" ] && cd "$project_dir" || true

    local desk_bin=""
    if [ "$mode" = "desktop" ]; then
        if ! desk_bin="$(find_opencode_desktop)"; then
            _opencode_desktop_missing_msg
            return 1
        fi
    fi

    if [ -n "$target" ] && [ "${target#-}" = "$target" ]; then
        local active_pair
        active_pair="$(load_active_state; echo "|${ACTIVE_PRESET}|${ACTIVE_MODEL}|${ACTIVE_SERVED_MODEL}|")"
        if ! server_up "$HOST" "$PORT" || [[ "$active_pair" != *"|${target}|"* ]]; then
            cmd_start "$target" --opencode || return 1
        else
            opencode_sync --all --quiet || true
        fi
    else
        # Sin modelo explícito: si estaba en target como flag, lo devolvemos a extra_args.
        [ -n "$target" ] && extra_args=("$target" "${extra_args[@]}")
        if ! server_up "$HOST" "$PORT"; then
            cmd_start "$DEFAULT_MODEL" --opencode || return 1
        else
            opencode_sync --all --quiet || true
        fi
    fi

    load_active_state
    local chosen="${ACTIVE_SERVED_MODEL:-$ACTIVE_MODEL}"
    if [ "$ACTIVE_BACKEND" = "strata" ] && [ "$chosen" = "$ACTIVE_MODEL" ] && [ -n "$ACTIVE_MODEL" ]; then
        chosen="$(_strata_default_served_id "$ACTIVE_MODEL")"
    fi
    if [ -z "$chosen" ]; then
        err "No hay ningún modelo activo para lanzar OpenCode."
        return 1
    fi

    local model_spec="asistenteiacode/${chosen}"
    if [ "$mode" = "desktop" ]; then
        if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -z "${ELECTRON_OZONE_PLATFORM_HINT:-}" ]; then
            export ELECTRON_OZONE_PLATFORM_HINT="auto"
        fi
        local desk_flags=()
        if [ "${ASISTENTEIACODE_DESKTOP_GPU:-0}" != "1" ]; then
            desk_flags+=(--disable-gpu)
        fi
        log "Lanzando OpenCode Desktop ($desk_bin) -> modelo: $model_spec"
        if [ "${ASISTENTEIACODE_OPENCODE_FG:-0}" = "1" ]; then
            exec "$desk_bin" "${desk_flags[@]}" "${extra_args[@]}"
        fi
        local desk_log="${TMPDIR:-/tmp}/opencode-desktop.log"
        if ! ( : >>"$desk_log" ) 2>/dev/null; then
            desk_log="${TMPDIR:-/tmp}/opencode-desktop-${USER:-user}.log"
        fi
        nohup "$desk_bin" "${desk_flags[@]}" "${extra_args[@]}" >"$desk_log" 2>&1 </dev/null &
        local desk_pid=$!
        ok "OpenCode Desktop iniciado (PID $desk_pid). En la app selecciona: $model_spec"
        return 0
    fi

    if ! command -v opencode >/dev/null 2>&1; then
        err "No se encontró el binario 'opencode' en PATH."
        return 1
    fi

    local oc_flags=()
    if [ "${ASISTENTEIACODE_OPENCODE_STANDALONE:-1}" != "0" ]; then
        oc_flags+=(--standalone)
    fi

    log "Lanzando 'opencode ${oc_flags[*]:-} $mode -m $model_spec'..."
    case "$mode" in
        run)  exec opencode "${oc_flags[@]}" run -m "$model_spec" "${extra_args[@]}" ;;
        mini) exec opencode "${oc_flags[@]}" mini -m "$model_spec" "${extra_args[@]}" ;;
        tui)  exec opencode "${oc_flags[@]}" "${extra_args[@]}" ;;
        *)    err "Modo opencode desconocido: $mode"; return 1 ;;
    esac
}
