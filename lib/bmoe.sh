#!/usr/bin/env bash
# Gestión, instalación (CLI + CUDA pack) y ejecución optimizada de BigMoeOnEdge (bmoe-server).
# Calibrado para RTX 4060 Ti 8 GiB VRAM + 15 GiB RAM + 16 hilos CPU + NVMe SSD.

find_bmoe_server() {
    if [ -n "${BMOE_SERVER_BIN:-}" ] && [ -x "$BMOE_SERVER_BIN" ]; then
        echo "$BMOE_SERVER_BIN"
        return 0
    fi
    local cand
    for cand in "$BMOE_DIR/bmoe-server" "$HOME/.local/bin/bmoe-server" "$HOME/.local/lib/bigmoeonedge/bmoe-server"; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    if command -v bmoe-server >/dev/null 2>&1; then
        command -v bmoe-server
        return 0
    fi
    return 1
}

find_bmoe_cli() {
    local srv dir cand
    srv="$(find_bmoe_server 2>/dev/null || true)"
    [ -n "$srv" ] && dir="$(dirname "$(readlink -f "$srv")")" || dir="$BMOE_DIR"
    for cand in "$dir/bmoe-cli" "$BMOE_DIR/bmoe-cli" "$HOME/.local/bin/bmoe-cli"; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    if command -v bmoe-cli >/dev/null 2>&1; then
        command -v bmoe-cli
        return 0
    fi
    return 1
}

bmoe_installed() {
    find_bmoe_server >/dev/null 2>&1
}

bmoe_cuda_installed() {
    local srv dir
    srv="$(find_bmoe_server 2>/dev/null || true)"
    [ -n "$srv" ] && dir="$(dirname "$(readlink -f "$srv")")" || dir="$BMOE_DIR"
    if find "$dir" "${BMOE_DATA_DIR:-$HOME/.local/share/bigmoeonedge}" -maxdepth 3 -name "*ggml-cuda*.so*" 2>/dev/null | grep -q .; then
        return 0
    fi
    return 1
}

bmoe_version() {
    local bin
    bin="$(find_bmoe_server)" || return 1
    "$bin" --version 2>&1 | head -n 1 | tr -d '\r'
}

bmoe_install() {
    local with_cuda=1 tag="latest"
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --no-cuda) with_cuda=0; shift ;;
            --cuda)    with_cuda=1; shift ;;
            --tag)     tag="${2:-latest}"; shift 2 ;;
            --tag=*)   tag="${1#*=}"; shift ;;
            -h|--help)
                cat <<'EOF'
Uso: asistenteiacode install-bmoe [--cuda|--no-cuda] [--tag latest|vX.Y.Z]

Instala BigMoeOnEdge (bmoe-cli + bmoe-server) y el pack NVIDIA CUDA oficial en
~/.local/lib/bigmoeonedge (sin sudo), verificando SHA-256 contra feed.json.
EOF
                return 0 ;;
            *) warn "Opción ignorada en install-bmoe: $1"; shift ;;
        esac
    done

    local arch target
    arch="$(uname -m)"
    case "$(uname -s)-$arch" in
        Linux-x86_64|Linux-amd64) target="linux-x86_64" ;;
        Linux-aarch64|Linux-arm64) target="linux-aarch64" ;;
        *) err "Arquitectura no soportada para install-bmoe: $(uname -s)-$arch"; return 1 ;;
    esac

    local feed_url
    if [ "$tag" = "latest" ]; then
        feed_url="https://github.com/Helldez/BigMoeOnEdge/releases/latest/download/feed.json"
    else
        feed_url="https://github.com/Helldez/BigMoeOnEdge/releases/download/${tag}/feed.json"
    fi

    local meta
    if ! meta="$(python3 - "$feed_url" "$target" "$with_cuda" <<'PY'
import json, sys, urllib.request

feed_url, target, with_cuda = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
req = urllib.request.Request(feed_url, headers={"User-Agent": "asistenteiacode"})
with urllib.request.urlopen(req, timeout=20) as r:
    feed = json.load(r)

ver = feed.get("version", "unknown")
arch_info = (feed.get("archives") or {}).get(target)
if not arch_info:
    sys.stderr.write(f"No hay archivo CLI para {target} en {feed_url}\n")
    sys.exit(1)

print(ver)
print(f"cli|{arch_info['url']}|{arch_info['sha256']}|{arch_info['size']}")

if with_cuda:
    for p in feed.get("packs") or []:
        if p.get("id") == "cuda" and p.get("target") == target:
            print(f"cuda|{p['url']}|{p['sha256']}|{p['size']}")
            break
PY
)"; then
        err "No se pudo leer el feed de BigMoeOnEdge ($feed_url)."
        return 1
    fi

    local rel_ver cli_line cuda_line tmp_dir stage_dir
    rel_ver="$(printf '%s\n' "$meta" | sed -n '1p')"
    cli_line="$(printf '%s\n' "$meta" | grep '^cli|' | head -n1 || true)"
    cuda_line="$(printf '%s\n' "$meta" | grep '^cuda|' | head -n1 || true)"

    if [ -z "$cli_line" ]; then
        err "Feed de BigMoeOnEdge incompleto."
        return 1
    fi

    tmp_dir="$(mktemp -d)"
    stage_dir="${BMOE_DIR}.tmp.$$"
    mkdir -p "$tmp_dir"

    _bmoe_fetch_and_verify() {
        local url="$1" expected_sha="$2" expected_size="$3" dest="$4"
        log "Descargando $(basename "$url") (~$(( expected_size / 1048576 )) MiB)..."
        if ! curl -fL --proto '=https' --proto-redir '=https' --connect-timeout 20 --retry 3 -C - -o "$dest" "$url"; then
            err "Falló la descarga de $url"
            return 1
        fi
        local got_sha
        got_sha="$(sha256sum "$dest" | awk '{print $1}')"
        if [ "$got_sha" != "$expected_sha" ]; then
            err "SHA-256 no coincide para $(basename "$dest") (esperado $expected_sha, recibido $got_sha)"
            return 1
        fi
        ok "Verificado SHA-256: $(basename "$dest")"
    }

    local _kind cli_url cli_sha cli_size
    IFS='|' read -r _kind cli_url cli_sha cli_size <<<"$cli_line"
    log "Instalando BigMoeOnEdge v${rel_ver} ($target) en $BMOE_DIR (sin sudo)..."
    if ! _bmoe_fetch_and_verify "$cli_url" "$cli_sha" "$cli_size" "$tmp_dir/bmoe-cli.tar.gz"; then
        rm -rf "$tmp_dir"
        return 1
    fi

    mkdir -p "$tmp_dir/extract"
    tar -xzf "$tmp_dir/bmoe-cli.tar.gz" -C "$tmp_dir/extract" || {
        err "Error extrayendo bmoe-cli.tar.gz"
        rm -rf "$tmp_dir"
        return 1
    }

    local top_dir
    top_dir="$(find "$tmp_dir/extract" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    if [ -z "$top_dir" ] || [ ! -x "$top_dir/bmoe-server" ]; then
        err "El archivo descargado no contiene bmoe-server ejecutable."
        rm -rf "$tmp_dir"
        return 1
    fi
    mv "$top_dir" "$stage_dir"

    if [ -n "$cuda_line" ]; then
        local cuda_url cuda_sha cuda_size
        IFS='|' read -r _kind cuda_url cuda_sha cuda_size <<<"$cuda_line"
        log "Instalando pack NVIDIA CUDA oficial junto a bmoe-server..."
        if ! _bmoe_fetch_and_verify "$cuda_url" "$cuda_sha" "$cuda_size" "$tmp_dir/bmoe-pack-cuda.tar.gz"; then
            rm -rf "$tmp_dir" "$stage_dir"
            return 1
        fi
        # Según docs/platforms.md, el pack CUDA no trae carpeta raíz: se extrae directamente junto a bmoe-cli/bmoe-server.
        tar -xzf "$tmp_dir/bmoe-pack-cuda.tar.gz" -C "$stage_dir" || {
            err "Error extrayendo pack CUDA"
            rm -rf "$tmp_dir" "$stage_dir"
            return 1
        }
    fi

    rm -rf "$tmp_dir"
    mkdir -p "$(dirname "$BMOE_DIR")" "$HOME/.local/bin" "$BMOE_MODELS_DIR"
    rm -rf "${BMOE_DIR}.old"
    [ -e "$BMOE_DIR" ] && mv "$BMOE_DIR" "${BMOE_DIR}.old"
    mv "$stage_dir" "$BMOE_DIR"
    rm -rf "${BMOE_DIR}.old"
    printf '%s\n' "$rel_ver" > "$BMOE_DIR/VERSION"

    ln -sf "$BMOE_DIR/bmoe-cli" "$HOME/.local/bin/bmoe-cli"
    ln -sf "$BMOE_DIR/bmoe-server" "$HOME/.local/bin/bmoe-server"

    local cuda_msg="CPU/Vulkan"
    bmoe_cuda_installed && cuda_msg="CUDA habilitado"
    ok "BigMoeOnEdge v${rel_ver} listo en $BMOE_DIR ($cuda_msg)"
}

bmoe_catalog_id_for_preset() {
    case "$1" in
        bmoe-minicpm5|minicpm5|MiniCPM5-15B-A2.5B-Q4_K_M.gguf)
            echo "minicpm5-15b-a2.5b-q4_k_m" ;;
        bmoe-qwen3.6|qwen3.6-35b-a3b-q4_k_m|Qwen3.6-35B-A3B-Q4_K_M.gguf)
            echo "qwen3.6-35b-a3b-q4_k_m" ;;
        bmoe-qwen4|bmoe-qwen4-64k|bmoe-qwen4-128k|bmoe-qwen4-256k|qwen4-35b-a3b-q4_k_m|Qwen4-35B-A3B-Q4_K_M.gguf)
            echo "qwen4-35b-a3b-q4_k_m" ;;
        bmoe-qwen3.8|qwen3.8-flash-next-q2_k|Qwen3.8-Flash-Next-Q2_K-00001-of-00002.gguf)
            echo "qwen3.8-flash-next-q2_k" ;;
        bmoe-qwen3.5-uncensored|bmoe-qwen3.5-uncensored-64k|bmoe-qwen3.5-uncensored-128k|qwen3.5-9b-uncensored-aggressive-q4_k_m|Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf)
            echo "qwen3.5-9b-uncensored-aggressive-q4_k_m" ;;
        bmoe-qwen4-balanced|bmoe-qwen4-balanced-64k|bmoe-qwen4-balanced-128k|bmoe-qwen4-balanced-256k|qwen4-35b-a3b-uncensored-balanced-q4_k_p|Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf)
            echo "qwen4-35b-a3b-uncensored-balanced-q4_k_p" ;;
        bmoe-gemma4|gemma-4-26b-a4b-it-q4_0|gemma-4-26B-A4B-it-Q4_0.gguf)
            echo "gemma-4-26b-a4b-it-q4_0" ;;
        *)
            echo "$1" ;;
    esac
}

bmoe_pull() {
    local target="${1:-bmoe-qwen4}"
    local with_mmproj=1
    shift || true
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --no-mmproj) with_mmproj=0; shift ;;
            --mmproj)    with_mmproj=1; shift ;;
            -h|--help)
                cat <<'EOF'
Uso: asistenteiacode pull-bmoe [bmoe-qwen4|bmoe-qwen4-balanced|bmoe-qwen3.5-uncensored|bmoe-qwen3.6|bmoe-minicpm5|bmoe-qwen3.8|bmoe-gemma4|<id_catalogo>] [--no-mmproj]

Descarga (con reanudación -C -) el modelo GGUF del catálogo de BigMoeOnEdge / Hugging Face
en ~/.local/share/bigmoeonedge/models (junto con su proyector mmproj o drafter si aplica).
EOF
                return 0 ;;
            *) warn "Opción ignorada en pull-bmoe: $1"; shift ;;
        esac
    done

    local cat_id
    cat_id="$(bmoe_catalog_id_for_preset "$target")"
    local catalog_url="https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/main/catalog/models.json"
    local files_list=""
    if [ "$cat_id" = "minicpm5-15b-a2.5b-q4_k_m" ]; then
        files_list="MiniCPM5-15B-A2.5B-Q4_K_M.gguf|https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
MiniCPM5-15B-A2.5B-DSpark.gguf|https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf"
    elif [ "$cat_id" = "qwen3.5-9b-uncensored-aggressive-q4_k_m" ]; then
        files_list="Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf|https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
        if [ "$with_mmproj" = "1" ]; then
            files_list="${files_list}
mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf|https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
        fi
    elif [ "$cat_id" = "qwen4-35b-a3b-uncensored-balanced-q4_k_p" ]; then
        files_list="Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf|https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced/resolve/main/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf"
        if [ "$with_mmproj" = "1" ]; then
            files_list="${files_list}
mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf|https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced/resolve/main/mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf"
        fi
    elif ! files_list="$(python3 - "$catalog_url" "$cat_id" "$with_mmproj" <<'PY'
import json, sys, urllib.request

url, cat_id, with_mmproj = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
req = urllib.request.Request(url, headers={"User-Agent": "asistenteiacode"})
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.load(r)

items = data if isinstance(data, list) else data.get("models", [])
match = None
for m in items:
    if isinstance(m, dict) and m.get("id") == cat_id:
        match = m
        break

if not match:
    avail = ", ".join(m.get("id", "?") for m in items if isinstance(m, dict))
    sys.stderr.write(f"Modelo '{cat_id}' no encontrado en el catálogo de BigMoeOnEdge. Disponibles: {avail}\n")
    sys.exit(1)

for f in match.get("files") or []:
    name = f.get("name") or ""
    furl = f.get("url") or ""
    if not name or not furl:
        continue
    print(f"{name}|{furl}")

# Intenta localizar proyector mmproj en el mismo repo HF si se solicitó.
if with_mmproj and match.get("files"):
    first_url = match["files"][0].get("url", "")
    parts = first_url.split("/")
    if "huggingface.co" in first_url and len(parts) >= 7:
        repo = f"{parts[3]}/{parts[4]}"
        api = f"https://huggingface.co/api/models/{repo}"
        try:
            with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "asistenteiacode"}), timeout=15) as rr:
                meta = json.load(rr)
            siblings = [s.get("rfilename", "") for s in meta.get("siblings") or [] if isinstance(s, dict)]
            # Preferir BF16/F16/Q8_0 para calidad visual sin peso excesivo.
            mm = [s for s in siblings if "mmproj" in s.lower() and s.lower().endswith(".gguf")]
            chosen = None
            for pref in ("bf16", "f16", "q8_0", ""):
                for cand in mm:
                    if pref in cand.lower():
                        chosen = cand
                        break
                if chosen:
                    break
            if chosen:
                print(f"{chosen}|https://huggingface.co/{repo}/resolve/main/{chosen}")
        except Exception:
            pass
PY
)"; then
        err "No se pudo resolver '$target' en el catálogo de BigMoeOnEdge."
        return 1
    fi

    local mmproj_dir="${BMOE_MMPROJ_DIR:-$BMOE_DATA_DIR/mmproj}"
    mkdir -p "$BMOE_MODELS_DIR" "$mmproj_dir"
    local name url dest
    while IFS='|' read -r name url; do
        [ -n "$name" ] && [ -n "$url" ] || continue
        if [[ "${name,,}" == *mmproj* ]]; then
            # Guardar mmproj fuera de models/ evita que bmoe-server lo auto-cargue en modo solo texto;
            # bmoe_find_mmproj() lo localiza automáticamente cuando se solicita --vision.
            dest="$mmproj_dir/$name"
        else
            dest="$BMOE_MODELS_DIR/$name"
        fi
        log "Descargando $name -> $dest ..."
        if ! curl -fL --proto '=https' --proto-redir '=https' --connect-timeout 20 --retry 3 -C - -o "$dest" "$url"; then
            err "Falló la descarga de $name"
            return 1
        fi
        ok "Descargado: $dest"
    done <<<"$files_list"
}

bmoe_find_mmproj() {
    local gguf_path="$1"
    local dir base prefix cand search_dir
    dir="$(dirname "$gguf_path")"
    base="$(basename "$gguf_path" .gguf)"
    local search_dirs=("${BMOE_MMPROJ_DIR:-$BMOE_DATA_DIR/mmproj}" "$dir/../mmproj" "$dir/mmproj" "$dir")

    # 1. Buscar mmproj exacto o del mismo prefijo (primero en mmproj/ aislado, luego en el directorio del GGUF).
    prefix="$(printf '%s' "$base" | sed -E 's/-(Q[0-9]|IQ[0-9]|UD-|F16|BF16).*$//')"
    for search_dir in "${search_dirs[@]}"; do
        [ -d "$search_dir" ] || continue
        for cand in "$search_dir"/*mmproj*.gguf "$search_dir"/*MMPROJ*.gguf; do
            [ -s "$cand" ] || continue
            if [ -n "$prefix" ] && [[ "$(basename "$cand")" == *"$prefix"* ]]; then
                echo "$cand"
                return 0
            fi
        done
    done
    # 2. Solo emparejar por familia explícita para no acoplar un mmproj ajeno (p. ej. Qwen3.6 a MiniCPM5).
    local family=""
    case "${base,,}" in
        *qwen4*)            family="qwen4" ;;
        *qwen3.6*)          family="qwen3.6" ;;
        *qwen3.5*)          family="qwen3.5" ;;
        *qwen3.8*)          family="qwen3.8" ;;
        *gemma-4*|*gemma4*) family="gemma" ;;
        *inkling*)          family="inkling" ;;
        *)                  return 1 ;;
    esac
    for search_dir in "${search_dirs[@]}"; do
        [ -d "$search_dir" ] || continue
        for cand in "$search_dir"/*mmproj*.gguf "$search_dir"/*MMPROJ*.gguf; do
            [ -s "$cand" ] || continue
            if [[ "${cand,,}" == *"$family"* ]]; then
                echo "$cand"
                return 0
            fi
        done
    done
    return 1
}

bmoe_find_drafter() {
    local gguf_path="$1"
    local dir base cand
    dir="$(dirname "$gguf_path")"
    base="$(basename "$gguf_path" .gguf)"
    case "${base,,}" in
        *minicpm5*)
            for cand in "$dir"/*MiniCPM5*DSpark*.gguf "$dir"/*minicpm5*dspark*.gguf; do
                [ -s "$cand" ] && { echo "$cand"; return 0; }
            done
            ;;
        *inkling-2-mini*)
            for cand in "$dir"/*Inkling-2-Mini*dspark*.gguf "$dir"/dspark*Inkling*.gguf; do
                [ -s "$cand" ] && { echo "$cand"; return 0; }
            done
            ;;
    esac
    return 1
}

bmoe_kv_types() {
    local cache="${1:-k8v4}"
    case "${cache,,}" in
        k8v4)        echo "q8_0 q4_0" ;;
        q8_0|int8|q8) echo "q8_0 q8_0" ;;
        q4_0|q4)     echo "q4_0 q4_0" ;;
        f16|fp16)    echo "f16 f16" ;;
        *)           echo "q8_0 q4_0" ;;
    esac
}

bmoe_wait_ready() {
    local pid="$1" host="$2" port="$3" timeout="${4:-300}" i=0
    while [ "$i" -lt "$timeout" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 2
        fi
        if curl -sf --max-time 2 "http://${host}:${port}/health" 2>/dev/null | grep -q '"ok"'; then
            local mid
            mid="$(fetch_served_model_id "$host" "$port" 2>/dev/null || true)"
            [ -n "$mid" ] && return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

bmoe_find_drafter() {
    local gguf_path="$1"
    local dir base cand
    dir="$(dirname "$gguf_path")"
    base="$(basename "$gguf_path" .gguf)"
    case "${base,,}" in
        *minicpm5*)
            for cand in "$dir"/*MiniCPM5*DSpark*.gguf "$dir"/*minicpm5*dspark*.gguf; do
                [ -s "$cand" ] && { echo "$cand"; return 0; }
            done
            ;;
        *inkling-2-mini*)
            for cand in "$dir"/*Inkling-2-Mini*dspark*.gguf "$dir"/dspark*Inkling*.gguf; do
                [ -s "$cand" ] && { echo "$cand"; return 0; }
            done
            ;;
    esac
    return 1
}

bmoe_has_vision_served() {
    local host="${1:-$HOST}" port="${2:-$PORT}"
    curl -sf --max-time 2 "http://${host}:${port}/v1/models" 2>/dev/null | python3 - <<'PY' 2>/dev/null
import json, sys
try:
    data = json.load(sys.stdin)
    items = data.get("data") or []
    mods = (items[0].get("modalities") or []) if items and isinstance(items[0], dict) else []
    sys.exit(0 if "image" in mods else 1)
except Exception:
    sys.exit(1)
PY
}

start_bmoe() {
    local mref="$1" host="$2" port="$3" ctx="$4" cache="$5" effort="$6" mtp="$7" fg="$8" vis="${9:-auto}"

    local srv_bin
    if ! srv_bin="$(find_bmoe_server)"; then
        err "BigMoeOnEdge (bmoe-server) no está instalado. Instálalo con: asistenteiacode install-bmoe"
        return 1
    fi

    if ! bmoe_cuda_installed; then
        warn "Pack CUDA de BigMoeOnEdge no detectado en $BMOE_DIR; ejecutará sin aceleración NVIDIA CUDA."
        warn "Instálalo con: asistenteiacode install-bmoe"
    fi

    local gguf_path
    if ! gguf_path="$(resolve_gguf_path "$mref")"; then
        local hint_preset
        hint_preset="$(bmoe_catalog_id_for_preset "$mref")"
        err "Modelo GGUF no encontrado: '$mref'"
        err "Descárgalo con: asistenteiacode pull-bmoe ${ACTIVE_PRESET:-$hint_preset}"
        err "O coloca un .gguf en: $BMOE_MODELS_DIR (o $LLAMA_MODELS_DIR)"
        return 1
    fi

    local ctk ctv
    read -r ctk ctv <<<"$(bmoe_kv_types "$cache")"

    local max_out=8192 budget=0
    if [ "${ctx:-0}" -ge 8192 ]; then
        max_out=$(( ctx / 8 ))
        [ "$max_out" -lt 4096 ] && max_out=4096
        [ "$max_out" -gt 16384 ] && max_out=16384
    fi
    budget="$(effort_reasoning_budget "$effort" "$max_out")"

    local mmproj_path=""
    if [ "${ASISTENTEIACODE_BMOE_VISION:-$vis}" != "no" ] && [ "${ASISTENTEIACODE_BMOE_VISION:-$vis}" != "off" ]; then
        mmproj_path="$(bmoe_find_mmproj "$gguf_path" 2>/dev/null || true)"
    fi

    local cache_floor="$BMOE_CACHE_FLOOR_MB"
    local cache_ceil="$BMOE_CACHE_CEIL_MB"
    local dev_headroom="$BMOE_DEVICE_HEADROOM_MB"
    if [ -n "$mmproj_path" ]; then
        # Con mmproj (~861 MiB) activo, preserva márgenes conservadores salvo override explícito.
        [ "${ASISTENTEIACODE_BMOE_CACHE_FLOOR_MB+x}" != "x" ] && [ "$cache_floor" -gt 4608 ] && cache_floor=4608
        [ "${ASISTENTEIACODE_BMOE_CACHE_CEIL_MB+x}" != "x" ] && [ "$cache_ceil" -gt 4608 ] && cache_ceil=4608
        [ "${ASISTENTEIACODE_BMOE_DEVICE_HEADROOM_MB+x}" != "x" ] && [ "$dev_headroom" -lt 1280 ] && dev_headroom=1280
    fi

    mkdir -p "$STATE_DIR" "$BMOE_DATA_DIR" "$BMOE_MODELS_DIR"
    local engine_log="$STATE_DIR/bmoe-engine.log"

    local cmd=(
        "$srv_bin"
        --host "$host"
        --port "$port"
        --data-dir "$BMOE_DATA_DIR"
        --models-dir "$BMOE_MODELS_DIR"
        --log-file "$engine_log"
        -m "$gguf_path"
        -c "$ctx"
        -ctk "$ctk"
        -ctv "$ctv"
        --cache-floor-mb "$cache_floor"
        --cache-ceil-mb "$cache_ceil"
        --device-cache-headroom-mb "$dev_headroom"
        --device-cache-warm
        --threads "${BMOE_THREADS:-8}"
        --threads-batch "${BMOE_THREADS_BATCH:-12}"
        --io-threads "$BMOE_IO_THREADS"
        --ubatch "${BMOE_UBATCH:-512}"
        --ctx-checkpoints "${BMOE_CTX_CHECKPOINTS:-6}"
        --checkpoint-min-step "${BMOE_CKPT_MIN_STEP:-16384}"
        --dense-weights anon
        --cache-prefill-cold
    )

    if [ "${BMOE_OVERLAP:-on}" != "off" ] && [ "${BMOE_OVERLAP:-on}" != "0" ]; then
        cmd+=(--overlap)
    fi

    if [ -d "$LLAMA_MODELS_DIR" ] && [ "$LLAMA_MODELS_DIR" != "$BMOE_MODELS_DIR" ]; then
        cmd+=(--scan-dir "$LLAMA_MODELS_DIR")
    fi

    if [ "${BMOE_AUTO_PLAN:-on}" != "off" ]; then
        cmd+=(--auto)
    fi

    if [ -n "$mmproj_path" ]; then
        cmd+=(--mmproj "$mmproj_path" --image-max-tokens "${BMOE_IMAGE_MAX_TOKENS:-768}")
    fi

    local cli_bin="" params_json=""
    cli_bin="$(find_bmoe_cli 2>/dev/null || true)"
    [ -n "$cli_bin" ] && params_json="$("$cli_bin" --describe-params 2>/dev/null || true)"

    if [ "$effort" = "off" ]; then
        cmd+=(--no-think)
        [[ "$params_json" == *'"reasoning-budget"'* ]] && cmd+=(--reasoning-budget 0)
    else
        cmd+=(--think)
        [[ "$params_json" == *'"reasoning-effort"'* ]] && cmd+=(--reasoning-effort "$effort")
        if [ "${budget:-0}" -gt 0 ] && [[ "$params_json" == *'"reasoning-budget"'* ]]; then
            cmd+=(--reasoning-budget "$budget")
        fi
    fi

    if [ "$mtp" = "on" ]; then
        local drafter_path=""
        drafter_path="$(bmoe_find_drafter "$gguf_path" 2>/dev/null || true)"
        if [ -n "$drafter_path" ]; then
            cmd+=(--drafter --drafter-file "$drafter_path" --drafter-on-devices)
        else
            cmd+=(--mtp)
        fi
        # El modo especulativo en bmoe requiere muestreo greedy (--temp 0).
        cmd+=(--temp 0)
    else
        # Evita bucles repetitivos infinitos de greedy puro (--temp 0 --repeat-penalty 1.0).
        case "${gguf_path,,}" in
            *minicpm5*)
                cmd+=(
                    --temp "${BMOE_TEMP:-0.6}"
                    --top-p 0.95
                    --top-k 40
                    --repeat-penalty "${BMOE_REPEAT_PENALTY:-1.08}"
                    --repeat-last-n 128
                    --presence-penalty "${BMOE_PRESENCE_PENALTY:-0.1}"
                )
                ;;
            *)
                cmd+=(
                    --temp "${BMOE_TEMP:-0.6}"
                    --top-p 0.95
                    --top-k 20
                    --repeat-penalty "${BMOE_REPEAT_PENALTY:-1.05}"
                    --repeat-last-n 128
                    --presence-penalty "${BMOE_PRESENCE_PENALTY:-0.05}"
                )
                ;;
        esac
    fi

    if [[ "$params_json" == *'"min-p"'* ]]; then
        cmd+=(--min-p 0)
    fi

    # GGML_CUDA_REGISTER_HOST=1 acelera ~15x el pinning en RAM host para el caché CUDA de expertos.
    export GGML_CUDA_REGISTER_HOST="${GGML_CUDA_REGISTER_HOST:-1}"

    local vis_desc="sin mmproj"
    [ -n "$mmproj_path" ] && vis_desc="mmproj=$(basename "$mmproj_path")"
    log "Arrancando BigMoeOnEdge ($(basename "$gguf_path"), ctx=${ctx}, kv=${ctk}/${ctv}, effort=${effort}, ram=${cache_floor}..${cache_ceil}MiB, vram_headroom=${dev_headroom}MiB, overlap=${BMOE_OVERLAP:-on}, auto=${BMOE_AUTO_PLAN:-on}, ${vis_desc})..."

    if [ "$fg" = "1" ]; then
        exec "${cmd[@]}"
    fi

    : > "$LOG_FILE"
    setsid "${cmd[@]}" >> "$LOG_FILE" 2>&1 </dev/null &
    local pid=$!
    printf '%s\n%s\n' "$pid" "$pid" > "$PID_FILE"

    local rc=0
    bmoe_wait_ready "$pid" "$host" "$port" 300 || rc=$?
    if [ "$rc" -ne 0 ]; then
        err "BigMoeOnEdge no respondió a tiempo en http://${host}:${port} (código=$rc)."
        tail -n 30 "$LOG_FILE" "$engine_log" 2>/dev/null >&2 || true
        stop_server >/dev/null 2>&1 || true
        return 1
    fi

    local served_id bmoe_active_vis="no"
    [ -n "$mmproj_path" ] && bmoe_active_vis="yes"
    served_id="$(fetch_served_model_id "$host" "$port" 2>/dev/null || basename "$gguf_path")"
    save_active_state "bmoe" "$(basename "$gguf_path")" "${ACTIVE_PRESET:-}" "$host" "$port" "$ctx" "$effort" "${ACTIVE_TOOLS:-true}" "$cache" "0" "cuda" "$served_id" "$mtp" "$bmoe_active_vis"

    ok "BigMoeOnEdge listo en http://${host}:${port}/v1 (modelo: ${served_id}, PID: ${pid})"
}
