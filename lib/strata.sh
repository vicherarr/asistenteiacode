#!/usr/bin/env bash
# Gestión e instalación de Strata (Niko1221/Strata) para asistenteiacode.

find_strata() {
    if [ -n "${STRATA_BIN:-}" ] && [ -x "$STRATA_BIN" ]; then
        echo "$STRATA_BIN"
        return 0
    fi
    if command -v strata >/dev/null 2>&1; then
        command -v strata
        return 0
    fi
    if [ -x "$HOME/.local/bin/strata" ]; then
        echo "$HOME/.local/bin/strata"
        return 0
    fi
    return 1
}

strata_installed() {
    find_strata >/dev/null 2>&1
}

strata_version() {
    local bin
    bin="$(find_strata)" || return 1
    "$bin" --version 2>&1 | head -n 1 | tr -d '\r'
}

strata_install() {
    local bin
    if bin="$(find_strata 2>/dev/null)"; then
        log "Strata ya instalado en $bin; comprobando actualizaciones..."
        "$bin" update || return 1
        ok "Strata actualizado: $(strata_version 2>/dev/null || echo 'listo')"
        return 0
    fi

    local tmp_sh
    tmp_sh="$(mktemp)"
    log "Instalando Strata CLI en espacio de usuario (~/.local/bin/strata, sin sudo)..."
    if ! curl -fsSL --connect-timeout 15 --max-time 120 \
        "https://github.com/Niko1221/Strata/releases/latest/download/install.sh" -o "$tmp_sh"; then
        rm -f "$tmp_sh"
        err "No se pudo descargar el instalador de Strata."
        return 1
    fi
    if ! STRATA_BIN_DIR="${STRATA_BIN_DIR:-$HOME/.local/bin}" sh "$tmp_sh"; then
        rm -f "$tmp_sh"
        err "Falló la instalación de Strata."
        return 1
    fi
    rm -f "$tmp_sh"
    ok "Strata listo: $(strata_version 2>/dev/null || echo "$HOME/.local/bin/strata")"
}

_strata_norm_kv() {
    case "${1,,}" in
        ""|none|q8|q8_0|int8) echo "int8" ;;
        q4|q4_0)              echo "q4_0" ;;
        k8v4)                 echo "k8v4" ;;
        k8v8)                 echo "k8v8" ;;
        fp8)                  echo "fp8" ;;
        fp16|f16)             echo "fp16" ;;
        *)                    echo "int8" ;;
    esac
}

strata_build_launch_args() {
    local ref="$1" host="$2" port="$3" ctx="$4" cache="$5" effort="$6"
    local mtp="${7:-$STRATA_MTP_MODE}" ram_keep="${8:-$STRATA_RAM_KEEP_GIB}"
    local vram_reserve="${9:-$STRATA_VRAM_RESERVE}" chunk="${10:-$STRATA_PREFILL_CHUNK}"
    local vision="${11:-$STRATA_VISION_MODE}"
    local family="" model="" model_path=""

    case "$ref" in
        *:*)
            family="${ref%%:*}"
            model="${ref#*:}"
            ;;
        *)
            if [ -e "$ref" ]; then
                model_path="$ref"
            else
                family="qwen4-35b-a3b"
                model="$ref"
            fi
            ;;
    esac

    [ "${ctx:-0}" -gt 0 ] || ctx=131072
    local kv
    kv="$(_strata_norm_kv "$cache")"

    local args=("launch")
    if [ -n "$model_path" ]; then
        args+=("--model-path" "$model_path")
    else
        args+=("--family" "$family" "--model" "$model")
    fi

    if [ "$family" != "qwen4-35b-a3b" ] && [[ "${ref,,}" != *qwen4* ]]; then
        vision="off"
    fi

    args+=(
        "--context" "$ctx"
        "--kv" "$kv"
        "--vision" "$vision"
        "--parallel" "1"
    )

    if [ "$host" = "127.0.0.1" ] || [ "$host" = "localhost" ]; then
        args+=("--access" "local")
    else
        args+=("--access" "address" "--listen" "$host")
    fi

    args+=("--port" "$port" "--no-api-key")

    if [ "$family" = "qwen4-35b-a3b" ] || [[ "${ref,,}" == *qwen4* ]]; then
        args+=(
            "--ple" "q4"
            "--mtp" "$mtp"
            "--loop" "off"
            "--effort" "$effort"
            "--set" "STRATA_RAM_KEEP_GIB=${ram_keep}"
            "--set" "STRATA_PIN_BY_NEED=1"
        )
        [ -n "$vram_reserve" ] && [ "$vram_reserve" != "auto" ] && args+=("--set" "vram-reserve=${vram_reserve}")
        [ -n "$chunk" ] && [ "$chunk" != "auto" ] && args+=("--set" "chunk=${chunk}")
    elif [ "$family" = "inkling-2-mini" ] || [[ "${ref,,}" == *inkling* ]]; then
        if [ "$mtp" = "off" ]; then
            args+=("--draft" "off")
        else
            args+=("--draft" "on")
        fi
    fi

    if [ -n "${STRATA_DATA_DIR:-}" ]; then
        args+=("--data-dir" "$STRATA_DATA_DIR")
    fi

    args+=("--no-tui" "--yes" "--restart")
    printf '%s\n' "${args[@]}"
}

stop_strata() {
    local bin
    bin="$(find_strata 2>/dev/null || true)"
    if [ -n "$bin" ]; then
        "$bin" launch --stop >/dev/null 2>&1 || true
    fi
    _kill_pattern "strata-q4-lite|strata-inkling|strata.*serve"
}

strata_apply_settings() {
    local host="${1:-$HOST}" port="${2:-$PORT}" effort="${3:-$DEFAULT_EFFORT}" ctx="${4:-131072}"
    local strata_effort="$effort" max_out=4096 budget=0 payload
    [ "$strata_effort" = "off" ] && strata_effort="none"
    if [ "${ctx:-0}" -ge 8192 ]; then
        max_out=$(( ctx / 8 ))
        [ "$max_out" -lt 4096 ] && max_out=4096
        [ "$max_out" -gt 16384 ] && max_out=16384
    fi
    budget="$(effort_reasoning_budget "$effort" "$max_out")"
    # POST /settings de Strata 0.1.75.x no habilita xhigh sin reiniciar el runconfig;
    # en cambio off|low|high y reasoning_budget_tokens sí aplican en vivo.
    if [ "$strata_effort" = "xhigh" ]; then
        return 2
    fi
    if [ "${budget:-0}" -gt 0 ]; then
        payload="{\"defaults\":{\"reasoning_effort\":\"${strata_effort}\",\"reasoning_budget_tokens\":${budget}}}"
    else
        # En Strata reasoning_budget_tokens=0 significa ilimitado; con off/none debe omitirse.
        payload="{\"defaults\":{\"reasoning_effort\":\"${strata_effort}\"}}"
    fi
    curl -sf --max-time 5 -X POST -H "Content-Type: application/json" \
        -d "$payload" "http://${host}:${port}/settings" >/dev/null 2>&1
}

_strata_prepare_serve_profile() {
    local ref="$1" host="$2" port="$3" ctx="$4" kv="$5" effort="$6"
    local mtp="$7" ram_keep="$8" vram_reserve="$9" chunk="${10}"
    local vision="${11:-$STRATA_VISION_MODE}" max_pixels="${12:-$STRATA_VISION_MAX_PIXELS}"
    local launch_dir="${ASISTENTEIACODE_STRATA_LAUNCH_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/strata/launch}"
    [ -d "$launch_dir" ] || return 1

    [ "${ctx:-0}" -gt 0 ] || ctx=131072
    local max_out=4096 budget=0
    if [ "$ctx" -ge 8192 ]; then
        max_out=$(( ctx / 8 ))
        [ "$max_out" -lt 4096 ] && max_out=4096
        [ "$max_out" -gt 16384 ] && max_out=16384
    fi
    budget="$(effort_reasoning_budget "$effort" "$max_out")"
    mkdir -p "$STATE_DIR"
    local out_json="$STATE_DIR/strata-coding.json"

    python3 - "$ref" "$host" "$port" "$ctx" "$kv" "$effort" "$mtp" "$ram_keep" "$vram_reserve" "$chunk" "$budget" "$launch_dir" "$STATE_DIR" "${STRATA_DATA_DIR:-}" "$out_json" "$vision" "$max_pixels" <<'PY' 2>/dev/null
import json
import os
import sys
from pathlib import Path

(
    ref,
    host,
    port_s,
    ctx_s,
    kv,
    effort,
    mtp,
    ram_keep,
    vram_reserve,
    chunk,
    budget_s,
    launch_dir,
    state_dir,
    strata_data_dir,
    out_json,
    vision,
    max_pixels,
) = sys.argv[1:18]

port = int(port_s)
ctx = int(ctx_s)
budget = int(budget_s)
ref_lower = ref.lower()
model_part = ref.split(":", 1)[1].lower() if ":" in ref else Path(ref).stem.lower()
launch_path = Path(launch_dir)


def _flag_val(args, flag):
    for i, item in enumerate(args[:-1]):
        if item == flag:
            return args[i + 1]
    return ""


def _set_flag(args, flag, value):
    out = []
    i = 0
    replaced = False
    while i < len(args):
        if args[i] == flag:
            if not replaced and value not in ("", "auto"):
                out.extend([flag, str(value)])
                replaced = True
            i += 2
            continue
        out.append(args[i])
        i += 1
    if not replaced and value not in ("", "auto"):
        out.extend([flag, str(value)])
    return out


def _del_flag(args, flag):
    out = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if (i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    return out


candidates = sorted(
    (p for p in launch_path.glob("*.json") if not p.name.endswith(".choices.json")),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)

chosen = None
for cand in candidates:
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(data, dict):
        continue
    args = data.get("args") or []
    model_file = _flag_val(args, "--model")
    if not model_file or not Path(model_file).is_file():
        continue
    if strata_data_dir:
        try:
            if os.path.commonpath([os.path.realpath(model_file), os.path.realpath(strata_data_dir)]) != os.path.realpath(strata_data_dir):
                continue
        except ValueError:
            continue
    if model_part and model_part not in str(data.get("model_name", "")).lower() and model_part not in Path(model_file).stem.lower():
        if ref_lower not in model_file.lower():
            continue
    cwd = data.get("cwd") or ""
    if cwd and not Path(cwd).is_dir():
        continue
    drafting = str(data.get("drafting", "off")).lower()
    if mtp.lower() != drafting:
        continue
    if chosen is None or _flag_val(args, "--max-ctx") == str(ctx):
        chosen = data
        if _flag_val(args, "--max-ctx") == str(ctx):
            break

if chosen is None:
    sys.exit(1)

new_cfg = dict(chosen)
args = list(new_cfg.get("args") or [])
args = _set_flag(args, "--max-ctx", str(ctx))
args = _set_flag(args, "--kv", kv)
args = _set_flag(args, "--vram-reserve", vram_reserve)
args = _set_flag(args, "--chunk", chunk)
args = _del_flag(args, "--vision-reserve-mib")
if vision.lower() != "off" and "qwen4" in ref_lower:
    model_path_val = _flag_val(args, "--model")
    v_cand = Path(model_path_val).parent / "Qwen4-35B-A3B-Vision.strata" if model_path_val else Path()
    if not v_cand.is_file() and strata_data_dir:
        v_cand = Path(strata_data_dir) / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Vision.strata"
    if not v_cand.is_file():
        v_cand = Path.home() / ".local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata"
    if v_cand.is_file():
        args = _set_flag(args, "--vision", str(v_cand))
        args = _set_flag(args, "--vision-device", vision.lower())
        if max_pixels not in ("", "off", "0"):
            args = _set_flag(args, "--vision-max-pixels", str(max_pixels))
    else:
        for f in ("--vision", "--vision-device", "--vision-max-pixels"):
            args = _del_flag(args, f)
else:
    for f in ("--vision", "--vision-device", "--vision-max-pixels"):
        args = _del_flag(args, f)
new_cfg["args"] = args
new_cfg["args_derived"] = list(args)
new_cfg["args_written"] = list(args)
user_args = list(new_cfg.get("user_args") or [])
if _flag_val(user_args, "--vram-reserve") or vram_reserve not in ("", "auto"):
    user_args = _set_flag(user_args, "--vram-reserve", vram_reserve)
if _flag_val(user_args, "--chunk") or chunk not in ("", "auto"):
    user_args = _set_flag(user_args, "--chunk", chunk)
new_cfg["user_args"] = user_args
new_cfg["host"] = host
new_cfg["port"] = port
new_cfg["open_browser"] = False
new_cfg["log"] = str(Path(state_dir) / "strata-engine.log")

cfg_effort = "off" if effort in ("off", "none") else effort
thinking = "off" if effort in ("off", "none") else "on"
new_cfg["effort"] = cfg_effort
new_cfg["reasoning_effort"] = cfg_effort
new_cfg["thinking"] = thinking
new_cfg["ui_thinking_written"] = thinking
new_cfg["effort_position"] = "end"
new_cfg["fit_max_tokens"] = True
new_cfg["reasoning_loop_recovery"] = "recover"
if budget > 0:
    new_cfg["reasoning_budget_tokens"] = budget
else:
    new_cfg.pop("reasoning_budget_tokens", None)

env_map = dict(new_cfg.get("env") or {})
env_map["STRATA_RAM_KEEP_GIB"] = str(ram_keep)
env_map["STRATA_PIN_BY_NEED"] = "1"
new_cfg["env"] = env_map

Path(out_json).write_text(json.dumps(new_cfg, indent=1) + "\n", encoding="utf-8")
print(out_json)
PY
}

start_strata() {
    local ref="$1" host="$2" port="$3" ctx="$4" cache="$5" effort="$6"
    local mtp="${7:-$STRATA_MTP_MODE}" ram_keep="${8:-$STRATA_RAM_KEEP_GIB}" fg="${9:-0}"
    local vram_reserve="${10:-$STRATA_VRAM_RESERVE}" chunk="${11:-$STRATA_PREFILL_CHUNK}"
    local vision="${12:-$STRATA_VISION_MODE}"
    local kv
    kv="$(_strata_norm_kv "$cache")"

    local bin
    if ! bin="$(find_strata)"; then
        err "Strata CLI no encontrado. Instálalo sin sudo con: asistenteiacode install-strata"
        return 1
    fi

    local profile="" serve_pid=""
    if profile="$(_strata_prepare_serve_profile "$ref" "$host" "$port" "$ctx" "$kv" "$effort" "$mtp" "$ram_keep" "$vram_reserve" "$chunk" "$vision")"; then
        log "Arrancando Strata ($ref, ctx=$ctx, kv=$kv, effort=$effort, mtp=$mtp, vision=$vision, ram_keep=${ram_keep}GiB, chunk=$chunk, recovery=recover)..."
        if [ "$fg" = "1" ]; then
            "$bin" serve --profile "$profile" 2>&1 | tee "$LOG_FILE" || return 1
        else
            setsid "$bin" serve --profile "$profile" >"$LOG_FILE" 2>&1 </dev/null &
            serve_pid=$!
        fi
    else
        local args=()
        mapfile -t args < <(strata_build_launch_args "$ref" "$host" "$port" "$ctx" "$cache" "$effort" "$mtp" "$ram_keep" "$vram_reserve" "$chunk" "$vision")

        log "Arrancando Strata ($ref, ctx=$ctx, kv=$kv, effort=$effort, mtp=$mtp, vision=$vision, ram_keep=${ram_keep}GiB)..."
        if [ "$fg" = "1" ]; then
            "$bin" "${args[@]}" 2>&1 | tee "$LOG_FILE" || return 1
        else
            if ! "$bin" "${args[@]}" >"$LOG_FILE" 2>&1 </dev/null; then
                err "Strata terminó con error durante el arranque. Últimas líneas del log:"
                tail -n 35 "$LOG_FILE" >&2 || true
                return 1
            fi
        fi
    fi

    # Espera hasta 60s a que Strata abra el socket OpenAI-compatible.
    local i=0
    while [ "$i" -lt 60 ]; do
        if server_up "$host" "$port"; then
            break
        fi
        if [ -n "$serve_pid" ] && ! kill -0 "$serve_pid" 2>/dev/null; then
            err "Strata serve terminó inesperadamente durante el arranque. Últimas líneas del log:"
            tail -n 35 "$LOG_FILE" >&2 || true
            return 1
        fi
        sleep 1
        i=$((i + 1))
    done

    if ! server_up "$host" "$port"; then
        err "Strata no respondió en http://${host}:${port}/v1/models. Revisa: asistenteiacode logs"
        return 1
    fi

    if [ -n "$profile" ]; then
        # Limpia posibles defaults compartidos de la WebUI si effort es xhigh o si veníamos de otro preset.
        if [ "$effort" = "xhigh" ]; then
            curl -sf --max-time 3 -X POST -H "Content-Type: application/json" \
                -d '{"defaults":null}' "http://${host}:${port}/settings" >/dev/null 2>&1 || true
        else
            strata_apply_settings "$host" "$port" "$effort" "$ctx" || true
        fi
    else
        strata_apply_settings "$host" "$port" "$effort" "$ctx" || true
    fi

    local engine_pid="" engine_pgid=""
    if [ -n "$serve_pid" ] && kill -0 "$serve_pid" 2>/dev/null; then
        engine_pid="$serve_pid"
    else
        engine_pid="$(pgrep -n -f "serve\.server.*--port ${port}|strata-q4-lite|strata-inkling" 2>/dev/null || true)"
    fi
    if [ -n "$engine_pid" ]; then
        engine_pgid="$(ps -o pgid= -p "$engine_pid" 2>/dev/null | tr -d '[:space:]' || echo "$engine_pid")"
        printf '%s\n%s\n' "$engine_pid" "$engine_pgid" > "$PID_FILE"
    fi

    local served
    served="$(fetch_served_model_id "$host" "$port")"
    if [ -n "$served" ]; then
        ACTIVE_SERVED_MODEL="$served"
        save_active_state "$ACTIVE_BACKEND" "$ACTIVE_MODEL" "$ACTIVE_PRESET" "$host" "$port" "$ctx" "$effort" "$ACTIVE_TOOLS" "$cache" "$ACTIVE_CPU_MOE_SPLIT" "$ACTIVE_LITERT_BACKEND" "$served" "$mtp" "${ACTIVE_VISION:-}"
    fi

    ok "Strata listo en http://${host}:${port}/v1 (modelo: ${served:-$ref})"
    return 0
}
