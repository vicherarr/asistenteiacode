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
    local rows=() key meta be mref ctx cache vis tfmt split threads batch res lbe desc pkey
    local seen="|"

    if [ -n "$ACTIVE_MODEL" ]; then
        rows+=("${ACTIVE_MODEL}|${ACTIVE_PRESET}|${ACTIVE_CTX:-8192}|${ACTIVE_BACKEND}")
        seen="${seen}${ACTIVE_MODEL}|"
    fi

    if [ "$sync_all" = "1" ] || [ -z "$ACTIVE_MODEL" ]; then
        for key in $PRESET_KEYS; do
            meta="$(preset_meta "$key")" || continue
            IFS='|' read -r be mref ctx cache vis tfmt split threads batch res lbe desc <<<"$meta"
            if [ "$be" = "tabby" ]; then
                model_present_tabby "$mref" || continue
            else
                model_present_litert "$mref" || continue
            fi
            case "$seen" in *"|${mref}|"*) continue ;; esac
            rows+=("${mref}|${key}|${ctx}|${be}")
            seen="${seen}${mref}|"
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
    fi

    printf '%s\n' "${rows[@]}"
}

opencode_sync() {
    local sync_all=0 dry_run=0 quiet=0
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --all)     sync_all=1 ;;
            --dry-run) dry_run=1 ;;
            --quiet)   quiet=1 ;;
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

    local out
    out="$(ROWS_TXT="$rows_txt" python3 - "$OPENCODE_CONFIG" "$host" "$port" "$dry_run" <<'PY'
import json, os, pathlib, sys

cfg_path = pathlib.Path(sys.argv[1])
host = sys.argv[2]
port = sys.argv[3]
dry_run = sys.argv[4] == "1"

if cfg_path.exists():
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
else:
    data = {"$schema": "https://opencode.ai/config.json"}

providers = data.setdefault("providers", {})
models = {}

for line in os.environ.get("ROWS_TXT", "").splitlines():
    line = line.strip()
    if not line:
        continue
    mref, preset, ctx_str, backend = (line.split("|") + ["", "", "8192", "tabby"])[:4]
    ctx = int(ctx_str) if ctx_str.isdigit() and int(ctx_str) > 0 else 4096
    low = mref.lower()
    tools = "deepseek-r1" not in low and "r1-distill" not in low
    label = f"{mref}" + (f" ({preset})" if preset else "") + f" [{backend}]"
    models[mref] = {
        "name": label,
        "capabilities": {
            "temperature": True,
            "tools": tools,
        },
        "limit": {
            "context": ctx,
            "output": min(4096, max(1024, ctx // 2)),
        },
    }

providers["asistenteiacode"] = {
    "name": "AsistenteIA Code (local)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
        "baseURL": f"http://{host}:{port}/v1",
        "apiKey": "asistenteiacode-local",
    },
    "models": models,
}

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

    if command -v opencode >/dev/null 2>&1; then
        opencode reload >/dev/null 2>&1 || true
    fi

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
    print(f"  - asistenteiacode/{mid}  (ctx={lim.get('context')}, tools={caps.get('tools')})")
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
    if command -v opencode >/dev/null 2>&1; then
        opencode reload >/dev/null 2>&1 || true
    fi
    ok "Provider 'asistenteiacode' eliminado de $OPENCODE_CONFIG (backup en ${OPENCODE_CONFIG}.bak-asistenteiacode)"
}

opencode_launch() {
    local mode="$1" target="${2:-}"
    shift $(( $# >= 2 ? 2 : $# )) || true
    local extra_args=("$@")

    if [ -n "$target" ] && [ "${target#--}" = "$target" ] && [ "$target" != "-" ]; then
        local active_pair
        active_pair="$(load_active_state; echo "${ACTIVE_PRESET}|${ACTIVE_MODEL}")"
        if ! server_up "$HOST" "$PORT" || [[ "$active_pair" != *"$target"* ]]; then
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
    if [ -z "$ACTIVE_MODEL" ]; then
        err "No hay ningún modelo activo para lanzar OpenCode."
        return 1
    fi
    if ! command -v opencode >/dev/null 2>&1; then
        err "No se encontró el binario 'opencode' en PATH."
        return 1
    fi

    local model_spec="asistenteiacode/${ACTIVE_MODEL}"
    log "Lanzando 'opencode $mode -m $model_spec'..."
    case "$mode" in
        run)  exec opencode run -m "$model_spec" "${extra_args[@]}" ;;
        mini) exec opencode mini -m "$model_spec" "${extra_args[@]}" ;;
        tui)  exec opencode "${extra_args[@]}" ;;
        *)    err "Modo opencode desconocido: $mode"; return 1 ;;
    esac
}
