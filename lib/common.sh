#!/usr/bin/env bash
# Funciones compartidas, catálogo de modelos y gestión de estado de asistenteiacode.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ASISTENTEIACODE_ENV_FILE:-$PROJECT_DIR/.env}"
STATE_DIR="${ASISTENTEIACODE_STATE_DIR:-$PROJECT_DIR/state}"
PID_FILE="${ASISTENTEIACODE_PID_FILE:-/tmp/asistenteiacode.pid}"
LOG_FILE="${ASISTENTEIACODE_LOG_FILE:-/tmp/asistenteiacode.log}"
OPENCODE_CONFIG="${ASISTENTEIACODE_OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}"

if [ -t 1 ]; then
    C_RESET=$'\033[0m'; C_B=$'\033[1m'; C_BLUE=$'\033[1;34m'
    C_GREEN=$'\033[1;32m'; C_YELLOW=$'\033[1;33m'; C_RED=$'\033[1;31m'; C_CYAN=$'\033[1;36m'
else
    C_RESET=""; C_B=""; C_BLUE=""; C_GREEN=""; C_YELLOW=""; C_RED=""; C_CYAN=""
fi

log()  { printf '%s[*]%s %s\n'  "$C_BLUE"   "$C_RESET" "$*"; }
ok()   { printf '%s[OK]%s %s\n' "$C_GREEN"  "$C_RESET" "$*"; }
warn() { printf '%s[!]%s %s\n'  "$C_YELLOW" "$C_RESET" "$*" >&2; }
err()  { printf '%s[x]%s %s\n'  "$C_RED"    "$C_RESET" "$*" >&2; }

cfg_read() {
    local key="$1" def="${2:-}" val=""
    if [ -f "$ENV_FILE" ]; then
        val=$(grep -E "^${key}=" "$ENV_FILE" 2>/dev/null | head -n1 | cut -d '=' -f2- | tr -d '[:space:]') || true
    fi
    echo "${val:-$def}"
}

cfg_set() {
    local key="$1" val="$2"
    mkdir -p "$(dirname "$ENV_FILE")"
    [ -f "$ENV_FILE" ] || cp "$PROJECT_DIR/config/coding.env.example" "$ENV_FILE" 2>/dev/null || : > "$ENV_FILE"
    if grep -qE "^${key}=" "$ENV_FILE" 2>/dev/null; then
        sed -i "s|^${key}=.*|${key}=${val}|" "$ENV_FILE"
    else
        printf '%s=%s\n' "$key" "$val" >> "$ENV_FILE"
    fi
}

reload_env() {
    HOST="${ASISTENTEIACODE_HOST:-$(cfg_read HOST 127.0.0.1)}"
    PORT="${ASISTENTEIACODE_PORT:-$(cfg_read PORT 5050)}"
    DEFAULT_MODEL="$(cfg_read DEFAULT_MODEL qwen4)"
    DEFAULT_EFFORT="$(cfg_read DEFAULT_EFFORT low)"
    ASISTENTEIA_DIR="${ASISTENTEIACODE_ASISTENTEIA_DIR:-$(cfg_read ASISTENTEIA_DIR "$HOME/.asistenteia")}"
    TABBY_DIR="${ASISTENTEIACODE_TABBY_DIR:-$(cfg_read TABBY_DIR "$ASISTENTEIA_DIR/exllama/tabbyAPI")}"
    LITERT_PYTHON="${ASISTENTEIACODE_LITERT_PYTHON:-$(cfg_read LITERT_PYTHON "$ASISTENTEIA_DIR/venv/bin/python")}"
    LITERT_MODELS_DIR="${ASISTENTEIACODE_LITERT_MODELS_DIR:-$(cfg_read LITERT_MODELS_DIR "$ASISTENTEIA_DIR/models")}"
}

reload_env

PRESET_KEYS="qwen4 qwen3.5 qwen3.5-4bpw qwen3-8b qwen3-vl lfm2.5 deepseek-r1 gemma-e4b gemma-12b"

# Formato: BACKEND|MODEL_REF|CTX|CACHE|VISION|TOOL_FMT|CPU_MOE_SPLIT|CPU_MOE_THREADS|MAX_BATCH|RESERVE_MIB|LITERT_BACKEND|DESC
preset_meta() {
    case "$1" in
        qwen4)
            echo "tabby|Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8|8192|Q4|no|qwen3_coder|176|8|1|384||Qwen4 35B-A3B EXL3 2.17bpw (híbrido GPU+CPU+NVMe)" ;;
        qwen3.5)
            echo "tabby|Qwen3.5-9B-exl3-3.00bpw|32768|Q8|no|qwen3_5|0|0|0|96||Qwen3.5 9B EXL3 3.00bpw (100% GPU, rápido)" ;;
        qwen3.5-4bpw)
            echo "tabby|Qwen3.5-9B-exl3-4.00bpw|16384|Q8|no|qwen3_5|0|0|0|96||Qwen3.5 9B EXL3 4.00bpw (100% GPU, mayor precisión)" ;;
        qwen3-8b)
            echo "tabby|Qwen3-8B-exl3-4bpw|8192|Q8|no|qwen3|0|0|0|96||Qwen3 8B EXL3 4bpw (100% GPU)" ;;
        qwen3-vl)
            echo "tabby|Qwen3-VL-8B-Instruct-3.5bpw|6144|Q8|yes||0|0|0|96||Qwen3-VL 8B EXL3 3.5bpw (texto + visión)" ;;
        lfm2.5)
            echo "tabby|LFM2.5-8B-A1B-exl3-6.10bpw|8192|Q8|no|lfm2_5|0|0|0|96||LFM2.5 8B-A1B MoE EXL3 6.10bpw (rápido)" ;;
        deepseek-r1)
            echo "tabby|DeepSeek-R1-Distill-Qwen-7B-4.0bpw|8192|Q8|no||0|0|0|96||DeepSeek-R1 Distill Qwen 7B EXL2 4.0bpw" ;;
        gemma-e4b)
            echo "litert|gemma-4-E4B-it.litertlm|0|none|no||0|0|0|0|gpu|Gemma 4 E4B LiteRT-LM (GPU, ctx nativo)" ;;
        gemma-12b)
            echo "litert|gemma-4-12B-it.litertlm|0|none|no||0|0|0|0|cpu|Gemma 4 12B LiteRT-LM (CPU por defecto, ctx nativo)" ;;
        *) return 1 ;;
    esac
}

validate_effort() {
    case "$1" in
        off|low|high|xhigh) return 0 ;;
        *) return 1 ;;
    esac
}

infer_tool_format() {
    case "$1" in
        *Qwen4*|*qwen4*)                echo "qwen3_coder" ;;
        Qwen3.5-*|Qwen3_5-*|*Qwen3.5*)  echo "qwen3_5" ;;
        *Qwen3-Coder*)                  echo "qwen3_coder" ;;
        *Qwen3*)                        echo "qwen3" ;;
        *[Gg]emma-4*|*[Gg]emma4*)       echo "gemma4" ;;
        *LFM2*)                         echo "lfm2_5" ;;
        *Mistral*|*Devstral*)           echo "mistral" ;;
        *)                              echo "" ;;
    esac
}

infer_thinking_kind() {
    case "$1" in
        *Qwen4*|*qwen4*)                    echo "qwen4" ;;
        *Qwen3.5*|*Qwen3_5*|*Qwen3*)        echo "qwen3" ;;
        *DeepSeek-R1*|*R1-Distill*|*LFM2*)  echo "always" ;;
        *)                                  echo "none" ;;
    esac
}

model_present_tabby() {
    local d="$TABBY_DIR/models/$1" f hlen
    [ -d "$d" ] || return 1
    for f in "$d"/*.safetensors; do
        [ -s "$f" ] || continue
        hlen="$(od -An -tu8 -N8 "$f" 2>/dev/null | tr -d '[:space:]')"
        case "$hlen" in ''|*[!0-9]*) continue ;; esac
        [ "${#hlen}" -le 9 ] || continue
        [ "$hlen" -gt 1 ] && [ "$hlen" -le 104857600 ] || continue
        [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt $(( hlen + 8 )) ] && return 0
    done
    return 1
}

model_present_litert() {
    local m="$1"
    [ -s "$m" ] && return 0
    [ -s "$LITERT_MODELS_DIR/$m" ] && return 0
    [ -s "$LITERT_MODELS_DIR/${m}.litertlm" ] && return 0
    return 1
}

resolve_litert_path() {
    local m="$1"
    if [ -s "$m" ]; then echo "$m"; return 0; fi
    if [ -s "$LITERT_MODELS_DIR/$m" ]; then echo "$LITERT_MODELS_DIR/$m"; return 0; fi
    if [ -s "$LITERT_MODELS_DIR/${m}.litertlm" ]; then echo "$LITERT_MODELS_DIR/${m}.litertlm"; return 0; fi
    return 1
}

# Devuelve BACKEND|MODEL_REF|CTX|CACHE|VISION|TOOL_FMT|CPU_MOE_SPLIT|CPU_MOE_THREADS|MAX_BATCH|RESERVE_MIB|LITERT_BACKEND|DESC|PRESET_KEY
resolve_model_spec() {
    local input="$1" meta
    if meta="$(preset_meta "$input" 2>/dev/null)"; then
        echo "${meta}|${input}"
        return 0
    fi
    if model_present_tabby "$input"; then
        local tfmt cache="Q8" split=0 threads=0 batch=0 reserve=96
        tfmt="$(infer_tool_format "$input")"
        if [ -f "$TABBY_DIR/models/$input/ngram_embedding.safetensors" ]; then
            cache="Q4"; split=176; threads=8; batch=1; reserve=384
        fi
        echo "tabby|${input}|8192|${cache}|no|${tfmt}|${split}|${threads}|${batch}|${reserve}||Modelo local EXL3/EXL2|"
        return 0
    fi
    if model_present_litert "$input"; then
        local p base
        p="$(resolve_litert_path "$input")"
        base="$(basename "$p")"
        echo "litert|${base}|0|none|no||0|0|0|0|gpu|Modelo local LiteRT-LM|"
        return 0
    fi
    return 1
}

list_tabby_models() {
    local d
    [ -d "$TABBY_DIR/models" ] || return 0
    for d in "$TABBY_DIR"/models/*/; do
        [ -d "$d" ] || continue
        d="${d%/}"
        model_present_tabby "$(basename "$d")" && basename "$d"
    done
}

list_litert_models() {
    local f
    [ -d "$LITERT_MODELS_DIR" ] || return 0
    for f in "$LITERT_MODELS_DIR"/*.litertlm; do
        [ -s "$f" ] || continue
        basename "$f"
    done
}

server_pid() {
    [ -f "$PID_FILE" ] || return 1
    local pid
    pid="$(head -n1 "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
    [ -n "$pid" ] || return 1
    kill -0 "$pid" 2>/dev/null && echo "$pid" || return 1
}

server_up() {
    local host="${1:-$HOST}" port="${2:-$PORT}"
    curl -sf --max-time 2 "http://${host}:${port}/v1/models" >/dev/null 2>&1
}

port_in_use() {
    local host="${1:-$HOST}" port="${2:-$PORT}"
    python3 - "$host" "$port" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((sys.argv[1], int(sys.argv[2])))
    sys.exit(1)
except OSError:
    sys.exit(0)
finally:
    s.close()
PY
}

asistenteia_running_on_gpu() {
    if systemctl --user is-active --quiet asistenteia-tabby.service 2>/dev/null; then
        return 0
    fi
    if systemctl --user is-active --quiet asistenteia.service 2>/dev/null; then
        return 0
    fi
    if pgrep -f "$ASISTENTEIA_DIR/.*src\.main" >/dev/null 2>&1; then
        return 0
    fi
    local our_pid="" p
    our_pid="$(server_pid 2>/dev/null || true)"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        [ "$p" = "$our_pid" ] && continue
        return 0
    done < <(pgrep -f "$TABBY_DIR/main\.py" 2>/dev/null || true)
    return 1
}

_kill_pid_graceful() {
    local pid="$1" pgid="${2:-}"
    if [ -n "$pgid" ]; then
        kill -TERM -- "-$pgid" 2>/dev/null || true
    elif [ -n "$pid" ]; then
        kill -TERM "$pid" 2>/dev/null || true
    fi
    for _ in $(seq 1 20); do
        [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null && break
        sleep 0.25
    done
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        [ -n "$pgid" ] && kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
}

_kill_pattern() {
    local pattern="$1" p pids=()
    while IFS= read -r p; do
        [ -n "$p" ] && [ "$p" != "$$" ] || continue
        pids+=("$p")
        kill -TERM "$p" 2>/dev/null || true
    done < <(pgrep -f "$pattern" 2>/dev/null || true)
    [ "${#pids[@]}" -eq 0 ] && return 0
    for _ in $(seq 1 12); do
        local alive=0
        for p in "${pids[@]}"; do
            kill -0 "$p" 2>/dev/null && { alive=1; break; }
        done
        [ "$alive" -eq 0 ] && return 0
        sleep 0.25
    done
    for p in "${pids[@]}"; do
        kill -KILL "$p" 2>/dev/null || true
    done
}

stop_asistenteia() {
    if [ -x "$ASISTENTEIA_DIR/scripts/stop-assistant.sh" ]; then
        "$ASISTENTEIA_DIR/scripts/stop-assistant.sh" >/dev/null 2>&1 || true
    fi
    if [ "${ASISTENTEIACODE_SKIP_SYSTEMD:-0}" != "1" ]; then
        systemctl --user stop asistenteia.service asistenteia-tabby.service 2>/dev/null || true
    fi
    sleep 1
}

stop_server() {
    local pid="" pgid=""
    if [ -f "$PID_FILE" ]; then
        pid="$(sed -n '1p' "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
        pgid="$(sed -n '2p' "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
        _kill_pid_graceful "$pid" "$pgid"
        rm -f "$PID_FILE"
    fi
    _kill_pattern "$STATE_DIR/tabby-coding\.yml|$PROJECT_DIR/server/litert_openai_server\.py"
    if ! pgrep -f "$TABBY_DIR/main\.py" >/dev/null 2>&1; then
        _kill_pattern "$TABBY_DIR/venv/bin/python.*multiprocessing\.(spawn|resource_tracker)"
    fi
}

stop_all() {
    local include_opencode=0
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --opencode) include_opencode=1 ;;
            *) warn "Opción ignorada en stop-all: $1" ;;
        esac
        shift
    done

    log "Deteniendo servidor de asistenteiacode..."
    stop_server

    log "Deteniendo AsistenteIA y procesos residuales de TabbyAPI/LiteRT..."
    stop_asistenteia
    _kill_pattern "$TABBY_DIR/main\.py|$TABBY_DIR/venv/bin/python.*multiprocessing\.(spawn|resource_tracker)|$ASISTENTEIA_DIR/.*(src\.main|stt_worker)"

    if command -v ollama >/dev/null 2>&1; then
        local m
        while IFS= read -r m; do
            [ -n "$m" ] || continue
            log "Descargando modelo de Ollama: $m"
            ollama stop "$m" >/dev/null 2>&1 || true
        done < <(ollama ps 2>/dev/null | awk 'NR>1 && $1!="" {print $1}')
    fi

    if [ "$include_opencode" = "1" ]; then
        log "Cerrando sesiones de opencode..."
        _kill_pattern "/\.opencode/bin/opencode"
    fi

    ok "Todo detenido y memoria liberada."
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null \
            | awk '{print "GPU:  " $0}'
    fi
    free -h | awk '/^Mem:/{print "RAM:  usada " $3 " / total " $2 " (disponible " $7 ")"}'
}

save_active_state() {
    mkdir -p "$STATE_DIR"
    cat > "$STATE_DIR/active.env" <<EOF
ACTIVE_BACKEND=$1
ACTIVE_MODEL=$2
ACTIVE_PRESET=$3
ACTIVE_HOST=$4
ACTIVE_PORT=$5
ACTIVE_CTX=$6
ACTIVE_EFFORT=$7
ACTIVE_TOOLS=$8
ACTIVE_CACHE=$9
ACTIVE_CPU_MOE_SPLIT=${10}
ACTIVE_LITERT_BACKEND=${11}
EOF
}

load_active_state() {
    ACTIVE_BACKEND="" ACTIVE_MODEL="" ACTIVE_PRESET="" ACTIVE_HOST="$HOST" ACTIVE_PORT="$PORT"
    ACTIVE_CTX=8192 ACTIVE_EFFORT="$DEFAULT_EFFORT" ACTIVE_TOOLS=true ACTIVE_CACHE=Q8
    ACTIVE_CPU_MOE_SPLIT=0 ACTIVE_LITERT_BACKEND=gpu
    if [ -f "$STATE_DIR/active.env" ]; then
        # shellcheck disable=SC1090
        source "$STATE_DIR/active.env"
    fi
}

wait_for_server() {
    local pid="$1" host="$2" port="$3" timeout="${4:-240}" i=0
    while [ "$i" -lt "$timeout" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 2
        fi
        if server_up "$host" "$port"; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}
