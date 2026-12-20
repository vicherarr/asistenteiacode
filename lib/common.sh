#!/usr/bin/env bash
# Funciones compartidas, catálogo de modelos y gestión de estado de asistenteiacode.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ASISTENTEIACODE_ENV_FILE:-$PROJECT_DIR/.env}"
STATE_DIR="${ASISTENTEIACODE_STATE_DIR:-$PROJECT_DIR/state}"
PID_FILE="${ASISTENTEIACODE_PID_FILE:-/tmp/asistenteiacode.pid}"
LOG_FILE="${ASISTENTEIACODE_LOG_FILE:-/tmp/asistenteiacode.log}"
OPENCODE_CONFIG="${ASISTENTEIACODE_OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}"
DSH_SETTINGS="${ASISTENTEIACODE_DSH_SETTINGS:-$HOME/.dsh/settings.yaml}"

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
    local def_data="${XDG_DATA_HOME:-$HOME/.local/share}/asistenteiacode"
    HOST="${ASISTENTEIACODE_HOST:-$(cfg_read HOST 127.0.0.1)}"
    PORT="${ASISTENTEIACODE_PORT:-$(cfg_read PORT 5050)}"
    DEFAULT_MODEL="$(cfg_read DEFAULT_MODEL qwen4)"
    DEFAULT_EFFORT="$(cfg_read DEFAULT_EFFORT low)"
    ASISTENTEIA_DIR="${ASISTENTEIACODE_ASISTENTEIA_DIR:-$(cfg_read ASISTENTEIA_DIR "$HOME/.asistenteia")}"
    TABBY_DIR="${ASISTENTEIACODE_TABBY_DIR:-$(cfg_read TABBY_DIR "$ASISTENTEIA_DIR/exllama/tabbyAPI")}"
    TABBY_CHUNK_SIZE="${ASISTENTEIACODE_TABBY_CHUNK_SIZE:-$(cfg_read TABBY_CHUNK_SIZE 1024)}"
    TABBY_SYSMEM_RECURRENT_MB="${ASISTENTEIACODE_TABBY_SYSMEM_RECURRENT_MB:-$(cfg_read TABBY_SYSMEM_RECURRENT_MB 256)}"
    TABBY_SYSMEM_KV_MB="${ASISTENTEIACODE_TABBY_SYSMEM_KV_MB:-$(cfg_read TABBY_SYSMEM_KV_MB 256)}"
    TABBY_SYSMEM_MULTIMODAL_MB="${ASISTENTEIACODE_TABBY_SYSMEM_MULTIMODAL_MB:-$(cfg_read TABBY_SYSMEM_MULTIMODAL_MB 64)}"
    TABBY_EMBED_STREAM_FROM_DISK="${ASISTENTEIACODE_TABBY_EMBED_STREAM_FROM_DISK:-$(cfg_read TABBY_EMBED_STREAM_FROM_DISK true)}"
    TABBY_RECURRENT_CKPT_PP="${ASISTENTEIACODE_TABBY_RECURRENT_CKPT_PP:-$(cfg_read TABBY_RECURRENT_CKPT_PP 0)}"
    TABBY_DISK_CACHE_DIR="${ASISTENTEIACODE_TABBY_DISK_CACHE_DIR-$(cfg_read TABBY_DISK_CACHE_DIR "$HOME/.cache/asistenteiacode/tabby-kv-disk")}"
    TABBY_DISK_CACHE_SIZE_MB="${ASISTENTEIACODE_TABBY_DISK_CACHE_SIZE_MB:-$(cfg_read TABBY_DISK_CACHE_SIZE_MB 20480)}"
    TABBY_DISK_CACHE_CKPT_INTERVAL="${ASISTENTEIACODE_TABBY_DISK_CACHE_CKPT_INTERVAL:-$(cfg_read TABBY_DISK_CACHE_CKPT_INTERVAL 8192)}"
    LITERT_PYTHON="${ASISTENTEIACODE_LITERT_PYTHON:-$(cfg_read LITERT_PYTHON "$ASISTENTEIA_DIR/venv/bin/python")}"
    LITERT_MODELS_DIR="${ASISTENTEIACODE_LITERT_MODELS_DIR:-$(cfg_read LITERT_MODELS_DIR "$ASISTENTEIA_DIR/models")}"

    ENGINES_DIR="${ASISTENTEIACODE_ENGINES_DIR:-$(cfg_read ENGINES_DIR "$def_data/engines")}"
    LLAMA_DIR="${ASISTENTEIACODE_LLAMA_DIR:-$(cfg_read LLAMA_DIR "$ENGINES_DIR/llama.cpp")}"
    LLAMA_SERVER_BIN="${ASISTENTEIACODE_LLAMA_SERVER_BIN:-$(cfg_read LLAMA_SERVER_BIN "")}"
    LLAMA_CUDA_VARIANT="${ASISTENTEIACODE_LLAMA_CUDA_VARIANT:-$(cfg_read LLAMA_CUDA_VARIANT cuda-13.5)}"
    LLAMA_MODELS_DIR="${ASISTENTEIACODE_LLAMA_MODELS_DIR:-$(cfg_read LLAMA_MODELS_DIR "$def_data/models/gguf")}"
    EXTRA_GGUF_DIRS="${ASISTENTEIACODE_EXTRA_GGUF_DIRS:-$(cfg_read EXTRA_GGUF_DIRS "$HOME/develop/strata/models")}"
    LLAMA_KV_CACHE="${ASISTENTEIACODE_LLAMA_KV_CACHE:-$(cfg_read LLAMA_KV_CACHE q8_0)}"
    LLAMA_THREADS="${ASISTENTEIACODE_LLAMA_THREADS:-$(cfg_read LLAMA_THREADS 8)}"
    LLAMA_THREADS_BATCH="${ASISTENTEIACODE_LLAMA_THREADS_BATCH:-$(cfg_read LLAMA_THREADS_BATCH 16)}"

    STRATA_BIN="${ASISTENTEIACODE_STRATA_BIN:-$(cfg_read STRATA_BIN "")}"
    STRATA_DATA_DIR="${ASISTENTEIACODE_STRATA_DATA_DIR:-$(cfg_read STRATA_DATA_DIR "")}"
    STRATA_RAM_KEEP_GIB="${ASISTENTEIACODE_STRATA_RAM_KEEP_GIB:-$(cfg_read STRATA_RAM_KEEP_GIB 5.0)}"
    STRATA_MTP_MODE="${ASISTENTEIACODE_STRATA_MTP_MODE:-$(cfg_read STRATA_MTP_MODE off)}"
    STRATA_VISION_MODE="${ASISTENTEIACODE_STRATA_VISION_MODE:-$(cfg_read STRATA_VISION_MODE cpu)}"
    STRATA_VISION_MAX_PIXELS="${ASISTENTEIACODE_STRATA_VISION_MAX_PIXELS:-$(cfg_read STRATA_VISION_MAX_PIXELS 786432)}"
    STRATA_VRAM_RESERVE="${ASISTENTEIACODE_STRATA_VRAM_RESERVE:-$(cfg_read STRATA_VRAM_RESERVE 1024)}"
    STRATA_PREFILL_CHUNK="${ASISTENTEIACODE_STRATA_PREFILL_CHUNK:-$(cfg_read STRATA_PREFILL_CHUNK 512)}"

    BMOE_DIR="${ASISTENTEIACODE_BMOE_DIR:-$(cfg_read BMOE_DIR "$HOME/.local/lib/bigmoeonedge")}"
    BMOE_SERVER_BIN="${ASISTENTEIACODE_BMOE_SERVER_BIN:-$(cfg_read BMOE_SERVER_BIN "")}"
    BMOE_DATA_DIR="${ASISTENTEIACODE_BMOE_DATA_DIR:-$(cfg_read BMOE_DATA_DIR "$HOME/.local/share/bigmoeonedge")}"
    BMOE_MODELS_DIR="${ASISTENTEIACODE_BMOE_MODELS_DIR:-$(cfg_read BMOE_MODELS_DIR "$BMOE_DATA_DIR/models")}"
    BMOE_CACHE_FLOOR_MB="${ASISTENTEIACODE_BMOE_CACHE_FLOOR_MB:-$(cfg_read BMOE_CACHE_FLOOR_MB 6144)}"
    BMOE_CACHE_CEIL_MB="${ASISTENTEIACODE_BMOE_CACHE_CEIL_MB:-$(cfg_read BMOE_CACHE_CEIL_MB 7680)}"
    BMOE_DEVICE_HEADROOM_MB="${ASISTENTEIACODE_BMOE_DEVICE_HEADROOM_MB:-$(cfg_read BMOE_DEVICE_HEADROOM_MB 640)}"
    BMOE_IO_THREADS="${ASISTENTEIACODE_BMOE_IO_THREADS:-$(cfg_read BMOE_IO_THREADS 4)}"
    BMOE_THREADS="${ASISTENTEIACODE_BMOE_THREADS:-$(cfg_read BMOE_THREADS 8)}"
    BMOE_THREADS_BATCH="${ASISTENTEIACODE_BMOE_THREADS_BATCH:-$(cfg_read BMOE_THREADS_BATCH 12)}"
    BMOE_OVERLAP="${ASISTENTEIACODE_BMOE_OVERLAP:-$(cfg_read BMOE_OVERLAP on)}"
    BMOE_UBATCH="${ASISTENTEIACODE_BMOE_UBATCH:-$(cfg_read BMOE_UBATCH 512)}"
    BMOE_CTX_CHECKPOINTS="${ASISTENTEIACODE_BMOE_CTX_CHECKPOINTS:-$(cfg_read BMOE_CTX_CHECKPOINTS 6)}"
    BMOE_CKPT_MIN_STEP="${ASISTENTEIACODE_BMOE_CKPT_MIN_STEP:-$(cfg_read BMOE_CKPT_MIN_STEP 16384)}"
    BMOE_IMAGE_MAX_TOKENS="${ASISTENTEIACODE_BMOE_IMAGE_MAX_TOKENS:-$(cfg_read BMOE_IMAGE_MAX_TOKENS 512)}"
    BMOE_KV_CACHE="${ASISTENTEIACODE_BMOE_KV_CACHE:-$(cfg_read BMOE_KV_CACHE k8v4)}"
    BMOE_AUTO_PLAN="${ASISTENTEIACODE_BMOE_AUTO_PLAN:-$(cfg_read BMOE_AUTO_PLAN on)}"

    REASONING_BUDGET_LOW="${ASISTENTEIACODE_REASONING_BUDGET_LOW:-$(cfg_read REASONING_BUDGET_LOW 1024)}"
    REASONING_BUDGET_HIGH="${ASISTENTEIACODE_REASONING_BUDGET_HIGH:-$(cfg_read REASONING_BUDGET_HIGH 2048)}"
    REASONING_BUDGET_XHIGH="${ASISTENTEIACODE_REASONING_BUDGET_XHIGH:-$(cfg_read REASONING_BUDGET_XHIGH 4096)}"
    DSH_LOCAL_VISION="${ASISTENTEIACODE_DSH_VISION:-$(cfg_read DSH_LOCAL_VISION off)}"

    # FreeLLMAPI (gateway local OpenAI-compatible en :3001/v1)
    FREELLMAPI_DIR="${ASISTENTEIACODE_FREELLMAPI_DIR:-$(cfg_read FREELLMAPI_DIR "$HOME/develop/freellm")}"
    FREELLMAPI_URL="${ASISTENTEIACODE_FREELLMAPI_URL:-$(cfg_read FREELLMAPI_URL "http://127.0.0.1:3001/v1")}"
    FREELLMAPI_API_KEY="${ASISTENTEIACODE_FREELLMAPI_API_KEY:-$(cfg_read FREELLMAPI_API_KEY "")}"
    FREELLMAPI_DEFAULT_MODEL="${ASISTENTEIACODE_FREELLMAPI_DEFAULT_MODEL:-$(cfg_read FREELLMAPI_DEFAULT_MODEL auto)}"
}

vision_flag_enabled() {
    case "${1,,}" in
        1|on|yes|true) return 0 ;;
        *) return 1 ;;
    esac
}

reload_env

PRESET_KEYS="qwen4 qwen4-128k qwen4-256k bmoe-qwen4-64k bmoe-qwen4 bmoe-qwen4-128k bmoe-qwen4-256k bmoe-qwen4-uncensored-64k bmoe-qwen4-uncensored bmoe-qwen4-uncensored-128k bmoe-qwen4-uncensored-256k bmoe-qwen4-balanced-64k bmoe-qwen4-balanced bmoe-qwen4-balanced-128k bmoe-qwen4-balanced-256k bmoe-qwen3.5-uncensored-64k bmoe-qwen3.5-uncensored bmoe-qwen3.5-uncensored-128k bmoe-qwen3.6 strata-qwen4 strata-inkling bmoe-minicpm5 bmoe-qwen3.8 bmoe-gemma4 llama-qwen3.6 llama-qwen4 llama-qwen3.5 qwen3.5 qwen3.5-128k qwen3.5-4bpw qwen3-8b qwen3-vl lfm2.5 deepseek-r1 gemma-e4b gemma-12b"

# Formato: BACKEND|MODEL_REF|CTX|CACHE|VISION|TOOL_FMT|CPU_MOE_SPLIT|CPU_MOE_THREADS|MAX_BATCH|RESERVE_MIB|LITERT_BACKEND|DESC
preset_meta() {
    case "$1" in
        strata-qwen4)
            echo "strata|qwen4-35b-a3b:Compact|131072|int8|yes|qwen3_coder|0|8|1|0||Qwen4 35B-A3B Compact + PLE-Q4 + Vision CPU (Strata 128K int8, MTP off)" ;;
        strata-inkling)
            echo "strata|inkling-2-mini:SQ-10|65536|fp8|no|native|0|8|1|0||Inkling-2-Mini SQ-10 + DFlash2 (Strata 64K fp8, nativo 8 GiB VRAM)" ;;
        bmoe-minicpm5)
            echo "bmoe|MiniCPM5-15B-A2.5B-Q4_K_M.gguf|131072|k8v4|no|jinja|0|8|1|1024||MiniCPM5 15B-A2.5B Q4_K_M (BigMoeOnEdge CUDA 128K k8v4, 2.5B activos)" ;;
        bmoe-qwen3.6)
            echo "bmoe|Qwen3.6-35B-A3B-Q4_K_M.gguf|131072|k8v4|yes|qwen3_coder|0|8|1|1280||Qwen3.6 35B-A3B Q4_K_M (BigMoeOnEdge CUDA+NVMe 128K k8v4 estable + Visión)" ;;
        bmoe-qwen4-64k)
            echo "bmoe|Qwen4-35B-A3B-Q4_K_M.gguf|65536|k8v4|yes|qwen3_coder|0|8|1|1280||Qwen4 35B-A3B Q4_K_M (BMOE CUDA+NVMe 64K k8v4 estable + Visión)" ;;
        bmoe-qwen4|bmoe-qwen4-128k)
            echo "bmoe|Qwen4-35B-A3B-Q4_K_M.gguf|131072|k8v4|yes|qwen3_coder|0|8|1|1280||Qwen4 35B-A3B Q4_K_M (BMOE CUDA+NVMe 128K k8v4 contexto grande + Visión)" ;;
        bmoe-qwen4-256k)
            echo "bmoe|Qwen4-35B-A3B-Q4_K_M.gguf|262144|q4_0|no|qwen3_coder|0|8|1|1280||Qwen4 35B-A3B Q4_K_M (BMOE CUDA+NVMe 256K q4_0 texto masivo, sin visión)" ;;
        bmoe-qwen4-uncensored-64k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf|65536|k8v4|yes|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Q4_K_M (BMOE CUDA+NVMe 64K k8v4 DealignAI, sin censura)" ;;
        bmoe-qwen4-uncensored|bmoe-qwen4-uncensored-128k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf|131072|k8v4|yes|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Q4_K_M (BMOE CUDA+NVMe 128K k8v4 DealignAI, sin censura)" ;;
        bmoe-qwen4-uncensored-256k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf|262144|q4_0|no|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Q4_K_M (BMOE CUDA+NVMe 256K q4_0 texto masivo, sin censura)" ;;
        bmoe-qwen4-balanced-64k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf|65536|k8v4|yes|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Balanced Q4_K_P (BMOE CUDA+NVMe 64K k8v4 HauhauCS, 0 rechazos)" ;;
        bmoe-qwen4-balanced|bmoe-qwen4-balanced-128k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf|131072|k8v4|yes|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Balanced Q4_K_P (BMOE CUDA+NVMe 128K k8v4 HauhauCS, 0 rechazos)" ;;
        bmoe-qwen4-balanced-256k)
            echo "bmoe|Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf|262144|q4_0|no|qwen3_coder|0|8|1|640||Qwen4 35B-A3B Uncensored Balanced Q4_K_P (BMOE CUDA+NVMe 256K q4_0 texto masivo, 0 rechazos)" ;;
        bmoe-qwen3.5-uncensored|bmoe-qwen3.5-uncensored-64k)
            echo "bmoe|Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf|65536|k8v4|yes|qwen3_5|0|8|1|640||Qwen3.5 9B Uncensored Aggressive Q4_K_M (BMOE 100% VRAM 64K k8v4, 0 rechazos)" ;;
        bmoe-qwen3.5-uncensored-128k)
            echo "bmoe|Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf|131072|k8v4|yes|qwen3_5|0|8|1|640||Qwen3.5 9B Uncensored Aggressive Q4_K_M (BMOE 100% VRAM 128K k8v4, 0 rechazos)" ;;
        bmoe-qwen3.8)
            echo "bmoe|Qwen3.8-Flash-Next-Q2_K-00001-of-00002.gguf|131072|k8v4|no|qwen3_coder|0|8|1|1024||Qwen3.8-Flash-Next 125B Q2_K (BigMoeOnEdge CUDA+NVMe 128K k8v4, frontera 125B)" ;;
        bmoe-gemma4)
            echo "bmoe|gemma-4-26B-A4B-it-Q4_0.gguf|131072|k8v4|yes|gemma4|0|8|1|1024||Gemma 4 26B-A4B Q4_0 + visión (BigMoeOnEdge CUDA+NVMe 128K k8v4)" ;;
        llama-qwen3.6)
            echo "llama|Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf|32768|q8_0|no|jinja|24|8|2048|512||Qwen3.6 35B-A3B IQ3_XXS GGUF (llama.cpp 32K q8_0, GPU+CPU)" ;;
        llama-qwen4)
            echo "llama|Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf|32768|q8_0|no|jinja|24|8|2048|512||Qwen4 35B-A3B IQ2_XS GGUF (llama.cpp 32K q8_0 mmap+lazy PLE)" ;;
        llama-qwen3.5)
            echo "llama|Qwen3.5-9B-UD-Q4_K_XL.gguf|65536|q8_0|no|jinja|0|8|2048|256||Qwen3.5 9B Q4_K_XL GGUF (llama.cpp 64K q8_0, 100% GPU rápido)" ;;
        qwen4)
            echo "tabby|Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8|65536|6,4|yes|qwen3_coder|196|8|1|768||Qwen4 35B-A3B EXL3 2.17bpw (Tabby 64K 6,4 estable + Visión + NVMe KV)" ;;
        qwen4-128k)
            echo "tabby|Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8|131072|Q4|yes|qwen3_coder|212|8|1|768||Qwen4 35B-A3B EXL3 2.17bpw (Tabby 128K Q4 contexto grande + Visión + NVMe KV)" ;;
        qwen4-256k)
            echo "tabby|Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8|262144|4,2|no|qwen3_coder|226|8|1|768||Qwen4 35B-A3B EXL3 2.17bpw (Tabby 256K 4,2 texto masivo + NVMe KV)" ;;
        qwen3.5)
            echo "tabby|Qwen3.5-9B-exl3-3.00bpw|32768|Q8|no|qwen3_5|0|0|0|96||Qwen3.5 9B EXL3 3.00bpw (100% GPU, rápido)" ;;
        qwen3.5-128k)
            echo "tabby|Qwen3.5-9B-exl3-3.00bpw|131072|Q4|no|qwen3_5|0|0|0|128||Qwen3.5 9B EXL3 3.00bpw (100% GPU, 128K Q4 respaldo Android)" ;;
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

# Presupuesto recomendado de tokens de razonamiento según effort y salida máxima.
# Devuelve 0 para off/none/desconocido (en Strata 0 significa ilimitado y no debe enviarse).
effort_reasoning_budget() {
    local effort="${1:-low}" max_out="${2:-0}"
    local budget=0
    case "$effort" in
        off|none) budget=0 ;;
        low)      budget="${REASONING_BUDGET_LOW:-1024}" ;;
        high)     budget="${REASONING_BUDGET_HIGH:-2048}" ;;
        xhigh)    budget="${REASONING_BUDGET_XHIGH:-4096}" ;;
        *)        budget=0 ;;
    esac
    if [ "$budget" -gt 0 ] && [ "${max_out:-0}" -gt 1024 ]; then
        local cap=$(( max_out - 1024 ))
        if [ "$budget" -gt "$cap" ]; then
            budget="$cap"
        fi
    fi
    echo "$budget"
}

nvidia_driver_mismatch() {
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    local out=""
    if out="$(nvidia-smi -L 2>&1)"; then
        return 1
    fi
    case "$out" in
        *mismatch*|*"Failed to initialize NVML"*)
            printf '%s\n' "Desajuste kernel $(uname -r) vs driver NVIDIA ($out). Reinicia el equipo para restaurar NVML/GPU."
            return 0
            ;;
    esac
    return 1
}

validate_backend() {
    case "$1" in
        tabby|litert|llama|strata|bmoe) return 0 ;;
        *) return 1 ;;
    esac
}

infer_tool_format() {
    case "$1" in
        *Qwen4*|*qwen4*)                echo "qwen3_coder" ;;
        Qwen3.5-*|Qwen3_5-*|*Qwen3.5*)  echo "qwen3_5" ;;
        *Qwen3-Coder*|*Qwen3.6*)        echo "qwen3_coder" ;;
        *Qwen3*)                        echo "qwen3" ;;
        *[Gg]emma-4*|*[Gg]emma4*)       echo "gemma4" ;;
        *LFM2*)                         echo "lfm2_5" ;;
        *Mistral*|*Devstral*)           echo "mistral" ;;
        *)                              echo "" ;;
    esac
}

infer_thinking_kind() {
    case "$1" in
        *Qwen4*|*qwen4*)                         echo "qwen4" ;;
        *Qwen3.6*|*qwen3.6*|*Qwen3.5*|*Qwen3_5*|*Qwen3*) echo "qwen3" ;;
        *DeepSeek-R1*|*R1-Distill*|*LFM2*)       echo "always" ;;
        *)                                       echo "none" ;;
    esac
}

model_supports_reasoning() {
    case "$1" in
        *inkling*|*Inkling*) echo "false" ;;
        *Qwen4*|*qwen4*|*Qwen3*|*qwen3*|*DeepSeek-R1*|*R1-Distill*|*LFM2*) echo "true" ;;
        *) echo "false" ;;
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
    local m="$1" d
    [ -s "$m" ] && return 0
    [ -s "$LITERT_MODELS_DIR/$m" ] && return 0
    [ -s "$LITERT_MODELS_DIR/${m}.litertlm" ] && return 0
    if [ -n "${EXTRA_LITERT_DIRS:-}" ]; then
        local IFS=':'
        for d in $EXTRA_LITERT_DIRS; do
            [ -d "$d" ] || continue
            [ -s "$d/$m" ] && return 0
            [ -s "$d/${m}.litertlm" ] && return 0
        done
    fi
    return 1
}

resolve_litert_path() {
    local m="$1" d
    if [ -s "$m" ]; then echo "$m"; return 0; fi
    if [ -s "$LITERT_MODELS_DIR/$m" ]; then echo "$LITERT_MODELS_DIR/$m"; return 0; fi
    if [ -s "$LITERT_MODELS_DIR/${m}.litertlm" ]; then echo "$LITERT_MODELS_DIR/${m}.litertlm"; return 0; fi
    if [ -n "${EXTRA_LITERT_DIRS:-}" ]; then
        local IFS=':'
        for d in $EXTRA_LITERT_DIRS; do
            [ -d "$d" ] || continue
            if [ -s "$d/$m" ]; then echo "$d/$m"; return 0; fi
            if [ -s "$d/${m}.litertlm" ]; then echo "$d/${m}.litertlm"; return 0; fi
        done
    fi
    return 1
}

_gguf_search_dirs() {
    local dirs=() d
    [ -n "${BMOE_MODELS_DIR:-}" ] && dirs+=("$BMOE_MODELS_DIR")
    [ -n "${LLAMA_MODELS_DIR:-}" ] && dirs+=("$LLAMA_MODELS_DIR")
    if [ -n "${EXTRA_GGUF_DIRS:-}" ]; then
        local IFS=':'
        for d in $EXTRA_GGUF_DIRS; do
            [ -n "$d" ] && dirs+=("$d")
        done
    fi
    printf '%s\n' "${dirs[@]}"
}

_is_secondary_gguf_shard() {
    case "$1" in
        *-00001-of-*.gguf) return 1 ;;
        *-000[0-9][0-9]-of-*.gguf) return 0 ;;
        *-PLE-*.gguf|*-ple-*.gguf|*mmproj*.gguf|*Vision*.gguf|*DSpark*.gguf|*dspark*.gguf) return 0 ;;
        *) return 1 ;;
    esac
}

resolve_gguf_path() {
    local ref="$1" d cand
    if [ -s "$ref" ] && [ "${ref%.gguf}" != "$ref" ]; then
        echo "$ref"
        return 0
    fi
    while IFS= read -r d; do
        [ -d "$d" ] || continue
        for cand in "$d/$ref" "$d/${ref}.gguf"; do
            if [ -s "$cand" ] && [ "${cand%.gguf}" != "$cand" ]; then
                echo "$cand"
                return 0
            fi
        done
        while IFS= read -r cand; do
            [ -s "$cand" ] && { echo "$cand"; return 0; }
        done < <(find "$d" -maxdepth 3 -type f \( -name "$ref" -o -name "${ref}.gguf" \) 2>/dev/null | head -n 1)
    done < <(_gguf_search_dirs)
    return 1
}

model_present_llama() {
    resolve_gguf_path "$1" >/dev/null 2>&1
}

list_llama_models() {
    local d f base seen="|"
    while IFS= read -r d; do
        [ -d "$d" ] || continue
        while IFS= read -r f; do
            [ -s "$f" ] || continue
            base="$(basename "$f")"
            _is_secondary_gguf_shard "$base" && continue
            case "$seen" in *"|${base}|"*) continue ;; esac
            seen="${seen}${base}|"
            printf '%s\n' "$f"
        done < <(find "$d" -maxdepth 3 -type f -name "*.gguf" 2>/dev/null | sort)
    done < <(_gguf_search_dirs)
}

_strata_data_candidates() {
    local dirs=()
    [ -n "${STRATA_DATA_DIR:-}" ] && dirs+=("$STRATA_DATA_DIR")
    dirs+=("${XDG_DATA_HOME:-$HOME/.local/share}/strata" "$HOME/Documents/Strata" "$HOME/.strata")
    printf '%s\n' "${dirs[@]}"
}

model_present_strata() {
    local ref="$1" marker="" d
    case "$ref" in
        qwen4-35b-a3b:Compact|*Qwen4-35B-A3B-Compact*)   marker="Qwen4-35B-A3B-Compact.strata" ;;
        qwen4-35b-a3b:Balanced|*Qwen4-35B-A3B-Balanced*) marker="Qwen4-35B-A3B-Balanced.strata" ;;
        qwen4-35b-a3b:Ultra|*Qwen4-35B-A3B-Ultra*)       marker="Qwen4-35B-A3B-Ultra.strata" ;;
        inkling-2-mini:SQ-10|*Inkling-2-Mini*10*)        marker="Inkling-2-Mini-SQ*-10.strata" ;;
        inkling-2-mini:SQ-15|*Inkling-2-Mini*15*)        marker="Inkling-2-Mini-SQ*-15.strata" ;;
        *) [ -e "$ref" ] && return 0 ;;
    esac
    [ -n "$marker" ] || return 1
    while IFS= read -r d; do
        [ -d "$d" ] || continue
        if find "$d" -maxdepth 4 -type f -name "$marker" -size +1M 2>/dev/null | grep -q .; then
            return 0
        fi
    done < <(_strata_data_candidates)
    return 1
}

_strata_preset_key_for_meta() {
    case "$1" in
        qwen4-35b-a3b:Compact) echo "strata-qwen4" ;;
        inkling-2-mini:SQ-10)  echo "strata-inkling" ;;
        *) echo "" ;;
    esac
}

_strata_default_served_id() {
    case "$1" in
        qwen4-35b-a3b:Compact)   echo "qwen4-35b-a3b-compact" ;;
        qwen4-35b-a3b:Balanced)  echo "qwen4-35b-a3b-balanced" ;;
        qwen4-35b-a3b:Ultra)     echo "qwen4-35b-a3b-ultra" ;;
        inkling-2-mini:SQ-10)    echo "inkling-2-mini-sq-10" ;;
        inkling-2-mini:SQ-15)    echo "inkling-2-mini-sq-15" ;;
        *) printf '%s\n' "$1" | tr '[:upper:]:' '[:lower:]-' ;;
    esac
}

# Devuelve BACKEND|MODEL_REF|CTX|CACHE|VISION|TOOL_FMT|CPU_MOE_SPLIT|CPU_MOE_THREADS|MAX_BATCH|RESERVE_MIB|LITERT_BACKEND|DESC|PRESET_KEY
resolve_model_spec() {
    local input="$1" engine_override="${2:-}" meta
    case "$input" in
        tabby:*)  engine_override="${engine_override:-tabby}";  input="${input#tabby:}" ;;
        litert:*) engine_override="${engine_override:-litert}"; input="${input#litert:}" ;;
        llama:*)  engine_override="${engine_override:-llama}";  input="${input#llama:}" ;;
        strata:*) engine_override="${engine_override:-strata}"; input="${input#strata:}" ;;
        bmoe:*)   engine_override="${engine_override:-bmoe}";   input="${input#bmoe:}" ;;
    esac

    if meta="$(preset_meta "$input" 2>/dev/null)"; then
        local p_be
        p_be="${meta%%|*}"
        if [ -z "$engine_override" ] || [ "$engine_override" = "$p_be" ]; then
            echo "${meta}|${input}"
            return 0
        fi
    fi

    if [ -z "$engine_override" ] || [ "$engine_override" = "tabby" ]; then
        local tabby_input="$input"
        case "$tabby_input" in
            "$TABBY_DIR"/models/*) tabby_input="${tabby_input#"$TABBY_DIR"/models/}" ;;
        esac
        if model_present_tabby "$tabby_input"; then
            local tfmt cache="Q8" split=0 threads=0 batch=0 reserve=96
            tabby_input="${tabby_input%/}"
            tfmt="$(infer_tool_format "$tabby_input")"
            if [ -f "$TABBY_DIR/models/$tabby_input/ngram_embedding.safetensors" ]; then
                cache="6,4"; split=196; threads=8; batch=1; reserve=768
            fi
            echo "tabby|${tabby_input}|8192|${cache}|no|${tfmt}|${split}|${threads}|${batch}|${reserve}||Modelo local EXL3/EXL2|"
            return 0
        fi
    fi

    if [ -z "$engine_override" ] || [ "$engine_override" = "litert" ]; then
        if model_present_litert "$input"; then
            local p base
            p="$(resolve_litert_path "$input")"
            base="$(basename "$p")"
            echo "litert|${base}|0|none|no||0|0|0|0|gpu|Modelo local LiteRT-LM|"
            return 0
        fi
    fi

    if [ "$engine_override" = "bmoe" ]; then
        local gp base
        if gp="$(resolve_gguf_path "$input")"; then
            base="$(basename "$gp")"
            echo "bmoe|${base}|131072|${BMOE_KV_CACHE}|yes|jinja|0|8|1|${BMOE_DEVICE_HEADROOM_MB}||Modelo local GGUF (BigMoeOnEdge CUDA+NVMe)|"
            return 0
        fi
    fi

    if [ -z "$engine_override" ] || [ "$engine_override" = "llama" ]; then
        local gp
        if gp="$(resolve_gguf_path "$input")"; then
            local base sz_gib ctx=65536 split=0 reserve=256
            base="$(basename "$gp")"
            sz_gib="$(stat -c %s "$gp" 2>/dev/null | awk '{printf "%.1f", $1/1073741824}' || echo 0)"
            if awk "BEGIN{exit !($sz_gib > 7.5)}"; then
                ctx=32768
                split=24
                reserve=512
            fi
            echo "llama|${base}|${ctx}|${LLAMA_KV_CACHE}|no|jinja|${split}|${LLAMA_THREADS}|2048|${reserve}||Modelo local GGUF (llama.cpp)|"
            return 0
        fi
    fi

    if [ "$engine_override" = "strata" ] || [[ "$input" == *:* ]]; then
        local s_ctx=131072 s_kv="int8"
        case "$input" in
            inkling-2-mini:*|*Inkling*) s_ctx=65536; s_kv="fp8" ;;
        esac
        local pkey
        pkey="$(_strata_preset_key_for_meta "$input")"
        echo "strata|${input}|${s_ctx}|${s_kv}|no|native|0|8|1|0||Modelo Strata|${pkey}"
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

fetch_served_model_id() {
    local host="${1:-$HOST}" port="${2:-$PORT}"
    local active_id=""
    active_id="$(curl -sf --max-time 2 "http://${host}:${port}/v1/model" 2>/dev/null | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
    if isinstance(data, dict) and data.get("id"):
        print(data["id"])
except Exception:
    pass
' 2>/dev/null || true)"
    if [ -n "$active_id" ]; then
        printf '%s\n' "$active_id"
        return 0
    fi
    curl -sf --max-time 3 "http://${host}:${port}/v1/models" 2>/dev/null | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
    items = data.get("data") or []
    if items and isinstance(items[0], dict) and items[0].get("id"):
        print(items[0]["id"])
except Exception:
    pass
' 2>/dev/null || true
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
    load_active_state
    if declare -F stop_strata >/dev/null 2>&1; then
        if [ "${ACTIVE_BACKEND:-}" = "strata" ] || pgrep -f "strata-q4-lite|strata-inkling|strata.*serve" >/dev/null 2>&1; then
            stop_strata >/dev/null 2>&1 || true
        fi
    fi

    local pid="" pgid=""
    if [ -f "$PID_FILE" ]; then
        pid="$(sed -n '1p' "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
        pgid="$(sed -n '2p' "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
        _kill_pid_graceful "$pid" "$pgid"
        rm -f "$PID_FILE"
    fi
    _kill_pattern "$STATE_DIR/tabby-coding\.yml|$PROJECT_DIR/server/litert_openai_server\.py|llama-server.*--port ${ACTIVE_PORT:-$PORT}([[:space:]]|$)|bmoe-server.*--port ${ACTIVE_PORT:-$PORT}([[:space:]]|$)"
    if ! pgrep -f "$TABBY_DIR/main\.py" >/dev/null 2>&1; then
        _kill_pattern "$TABBY_DIR/venv/bin/python.*multiprocessing\.(spawn|resource_tracker)"
    fi
}

ensure_single_local_model_slot() {
    local host="${1:-$HOST}" port="${2:-$PORT}" stop_asist="${3:-0}"

    # 1. Detener siempre la instancia previa gestionada por asistenteiacode (aunque PID_FILE esté desfasado)
    stop_server

    # 2. Detener otros motores LLM locales residuales para asegurar un único modelo cargado en VRAM/RAM
    if [ "${ASISTENTEIACODE_SKIP_GLOBAL_ENGINE_CLEANUP:-0}" != "1" ]; then
        if declare -F stop_strata >/dev/null 2>&1 && pgrep -f "strata-q4-lite|strata-inkling|strata.*serve" >/dev/null 2>&1; then
            stop_strata >/dev/null 2>&1 || true
        fi
        _kill_pattern "llama-server|bmoe-server|$PROJECT_DIR/server/litert_openai_server\.py|$STATE_DIR/tabby-coding\.yml"
        if command -v ollama >/dev/null 2>&1; then
            local m
            while IFS= read -r m; do
                [ -n "$m" ] || continue
                log "Descargando modelo previo de Ollama: $m"
                ollama stop "$m" >/dev/null 2>&1 || true
            done < <(ollama ps 2>/dev/null | awk 'NR>1 && $1!="" {print $1}')
        fi
    fi

    # 3. Detener AsistenteIA si ocupa GPU y se solicitó modo exclusivo
    if asistenteia_running_on_gpu; then
        if [ "$stop_asist" = "1" ] || [ "${ASISTENTEIACODE_AUTO_STOP_ASISTENTE:-0}" = "1" ]; then
            log "Deteniendo AsistenteIA para liberar GPU..."
            stop_asistenteia
        fi
    fi

    # 4. Esperar a que el puerto objetivo quede realmente libre tras cerrar el motor anterior
    local i
    for i in $(seq 1 16); do
        port_in_use "$host" "$port" || break
        sleep 0.25
    done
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

    if declare -F stop_strata >/dev/null 2>&1; then
        stop_strata >/dev/null 2>&1 || true
    fi

    log "Deteniendo AsistenteIA y procesos residuales (TabbyAPI/LiteRT/llama.cpp/Strata/BigMoeOnEdge)..."
    stop_asistenteia
    _kill_pattern "$TABBY_DIR/main\.py|$TABBY_DIR/venv/bin/python.*multiprocessing\.(spawn|resource_tracker)|$ASISTENTEIA_DIR/.*(src\.main|stt_worker)|llama-server|bmoe-server|strata-q4-lite|strata-inkling"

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
        _kill_pattern "/\.opencode/bin/opencode|/usr/bin/opencode([[:space:]]|$)|/usr/bin/opencode-desktop|opencode-desktop/app\.asar|/usr/lib/opencode"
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
ACTIVE_SERVED_MODEL=${12:-$2}
ACTIVE_MTP=${13:-auto}
ACTIVE_VISION=${14:-}
EOF
}

load_active_state() {
    ACTIVE_BACKEND="" ACTIVE_MODEL="" ACTIVE_PRESET="" ACTIVE_HOST="$HOST" ACTIVE_PORT="$PORT"
    ACTIVE_CTX=32768 ACTIVE_EFFORT="$DEFAULT_EFFORT" ACTIVE_TOOLS=true ACTIVE_CACHE=q8_0
    ACTIVE_CPU_MOE_SPLIT=0 ACTIVE_LITERT_BACKEND=gpu ACTIVE_SERVED_MODEL="" ACTIVE_MTP="$STRATA_MTP_MODE"
    ACTIVE_VISION=""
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
