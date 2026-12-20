#!/usr/bin/env bash
# Gestión e instalación de llama.cpp (llama-server) y descarga GGUF para asistenteiacode.

find_llama_server() {
    if [ -n "${LLAMA_SERVER_BIN:-}" ] && [ -x "$LLAMA_SERVER_BIN" ]; then
        echo "$LLAMA_SERVER_BIN"
        return 0
    fi
    local cand
    for cand in "$LLAMA_DIR/bin/llama-server" "$LLAMA_DIR/llama-server"; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    if command -v llama-server >/dev/null 2>&1; then
        command -v llama-server
        return 0
    fi
    return 1
}

llama_installed() {
    find_llama_server >/dev/null 2>&1
}

llama_ld_library_path() {
    local bin dir paths=()
    bin="$(find_llama_server 2>/dev/null || true)"
    [ -n "$bin" ] && dir="$(dirname "$bin")" || dir="$LLAMA_DIR"
    for cand in "$LLAMA_DIR/lib" "$LLAMA_DIR/bin" "$LLAMA_DIR" "$dir" "$dir/../lib"; do
        [ -d "$cand" ] && paths+=("$cand")
    done
    local joined
    joined="$(IFS=:; echo "${paths[*]}")"
    echo "${joined}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

llama_version() {
    local bin
    bin="$(find_llama_server)" || return 1
    LD_LIBRARY_PATH="$(llama_ld_library_path)" "$bin" --version 2>&1 | head -n 1 | tr -d '\r'
}

llama_install() {
    local backend="cuda" variant="${LLAMA_CUDA_VARIANT:-cuda-13.5}" tag="latest"
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --backend)   backend="${2:-cuda}"; shift 2 ;;
            --backend=*) backend="${1#*=}"; shift ;;
            --cuda)      variant="cuda-${2:-13.5}"; shift 2 ;;
            --cuda=*)    variant="cuda-${1#*=}"; shift ;;
            --tag)       tag="${2:-latest}"; shift 2 ;;
            --tag=*)     tag="${1#*=}"; shift ;;
            *) warn "Opción ignorada en install-llama: $1"; shift ;;
        esac
    done

    local urls
    if ! urls="$(python3 - "$backend" "$variant" "$tag" <<'PY'
import json, sys, urllib.request

backend, variant, tag = sys.argv[1].lower(), sys.argv[2].lower(), sys.argv[3]
api = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12"
req = urllib.request.Request(api, headers={"User-Agent": "asistenteiacode"})
with urllib.request.urlopen(req, timeout=20) as r:
    releases = json.load(r)

chosen = None
for rel in releases:
    if rel.get("draft"):
        continue
    rtag = rel.get("tag_name", "")
    if tag != "latest":
        if rtag == tag:
            chosen = rel
            break
    elif rtag.startswith("b") and rel.get("assets"):
        chosen = rel
        break

if not chosen:
    sys.stderr.write("No se encontró ninguna release válida en ggml-org/llama.cpp\n")
    sys.exit(1)

rtag = chosen["tag_name"]
assets = {a["name"]: a["browser_download_url"] for a in chosen.get("assets", [])}

if backend == "cuda":
    main_pat = f"llama-{rtag}-bin-ubuntu-{variant}-x64.tar.gz"
    cudart_pat = f"cudart-llama-{rtag}-bin-ubuntu-{variant}-x64.tar.gz"
    if main_pat not in assets:
        sys.stderr.write(f"Asset no encontrado: {main_pat}\n")
        sys.exit(1)
    print(rtag)
    print(assets[main_pat])
    if cudart_pat in assets:
        print(assets[cudart_pat])
elif backend == "vulkan":
    main_pat = f"llama-{rtag}-bin-ubuntu-vulkan-x64.tar.gz"
    if main_pat not in assets:
        sys.stderr.write(f"Asset no encontrado: {main_pat}\n")
        sys.exit(1)
    print(rtag)
    print(assets[main_pat])
elif backend == "cpu":
    main_pat = f"llama-{rtag}-bin-ubuntu-x64.tar.gz"
    if main_pat not in assets:
        sys.stderr.write(f"Asset no encontrado: {main_pat}\n")
        sys.exit(1)
    print(rtag)
    print(assets[main_pat])
else:
    sys.stderr.write(f"Backend no soportado para install-llama: {backend}\n")
    sys.exit(1)
PY
)"; then
        err "No se pudo resolver la descarga de llama.cpp."
        return 1
    fi

    local rel_tag tmp_dir stage_dir url fname
    rel_tag="$(printf '%s\n' "$urls" | sed -n '1p')"
    tmp_dir="$(mktemp -d)"
    stage_dir="${LLAMA_DIR}.tmp.$$"
    mkdir -p "$stage_dir/bin" "$stage_dir/lib"

    log "Instalando llama.cpp $rel_tag ($backend / $variant) en $LLAMA_DIR (sin sudo)..."
    while IFS= read -r url; do
        [ -n "$url" ] || continue
        fname="$(basename "$url")"
        log "Descargando $fname..."
        if ! curl -fSL --connect-timeout 15 --retry 2 -o "$tmp_dir/$fname" "$url"; then
            err "Falló la descarga de $fname"
            rm -rf "$tmp_dir" "$stage_dir"
            return 1
        fi
        tar -xzf "$tmp_dir/$fname" -C "$tmp_dir" || {
            err "Error extrayendo $fname"
            rm -rf "$tmp_dir" "$stage_dir"
            return 1
        }
    done < <(printf '%s\n' "$urls" | sed -n '2,$p')

    # Reorganiza binarios y librerías (.so*) manteniendo RPATH/LD_LIBRARY_PATH limpio.
    while IFS= read -r -d '' f; do
        local b
        b="$(basename "$f")"
        case "$b" in
            *.so|*.so.*) cp -a "$f" "$stage_dir/lib/" ;;
            *)
                if [ -x "$f" ]; then
                    cp -a "$f" "$stage_dir/bin/"
                fi
                ;;
        esac
    done < <(find "$tmp_dir" \( -type f -o -type l \) -print0 2>/dev/null)

    # Algunos tarballs traen symlinks .so junto a los binarios; también los conservamos en lib/.
    rm -rf "$tmp_dir"
    if [ ! -x "$stage_dir/bin/llama-server" ]; then
        err "No se encontró 'llama-server' tras extraer el paquete."
        rm -rf "$stage_dir"
        return 1
    fi

    mkdir -p "$(dirname "$LLAMA_DIR")"
    rm -rf "${LLAMA_DIR}.old"
    [ -d "$LLAMA_DIR" ] && mv "$LLAMA_DIR" "${LLAMA_DIR}.old"
    mv "$stage_dir" "$LLAMA_DIR"
    rm -rf "${LLAMA_DIR}.old"

    printf '%s\n' "$rel_tag" > "$LLAMA_DIR/VERSION"
    local ver
    ver="$(LD_LIBRARY_PATH="$LLAMA_DIR/lib:$LLAMA_DIR/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$LLAMA_DIR/bin/llama-server" --version 2>&1 | head -n 1 || true)"
    ok "llama.cpp listo en $LLAMA_DIR (${ver:-$rel_tag})"
}

llama_gguf_inspect() {
    local gguf_path="$1"
    python3 - "$gguf_path" <<'PY' 2>/dev/null || echo "unknown|0|0|0|0"
import struct, sys

path = sys.argv[1]
arch = "unknown"
experts = 0
blocks = 0
has_ple = 0
has_mtp = 0

try:
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError("not gguf")

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_or_read(t, want=False):
            if t == 8:
                return read_str() if want else f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(cnt):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                elif et in scalar_sz:
                    f.seek(cnt * scalar_sz[et], 1)
                return None
            if t in scalar_sz:
                raw = f.read(scalar_sz[t])
                if not want:
                    return None
                fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
                return struct.unpack(fmt, raw)[0]
            raise ValueError(f"unknown gguf type {t}")

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            want = k == "general.architecture" or k.endswith((".block_count", ".expert_count"))
            val = skip_or_read(vt, want=want)
            if k == "general.architecture" and isinstance(val, str):
                arch = val
            elif k.endswith(".block_count") and isinstance(val, int):
                blocks = val
            elif k.endswith(".expert_count") and isinstance(val, int):
                experts = val

        # Inspeccionar los nombres de tensores (PLE / MTP) dentro del mismo archivo o shards.
        for _ in range(min(n_tensors, 2500)):
            tname = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            f.seek(nd * 8 + 4 + 8, 1)
            low = tname.lower()
            if "per_layer_token_embd" in low:
                has_ple = 1
            if "nextn" in low or "mtp." in low:
                has_mtp = 1
except Exception:
    pass

# En Qwen4 GGUF multiparte, la tabla PLE suele vivir en el shard 2.
lowp = path.lower()
if "qwen4" in lowp and has_ple == 0:
    has_ple = 1

print(f"{arch}|{experts}|{blocks}|{has_ple}|{has_mtp}")
PY
}

_llama_norm_kv() {
    case "${1,,}" in
        q8|q8_0|int8) echo "q8_0" ;;
        q4|q4_0)      echo "q4_0" ;;
        q5|q5_0)      echo "q5_0" ;;
        q5_1)         echo "q5_1" ;;
        q4_1)         echo "q4_1" ;;
        iq4_nl)       echo "iq4_nl" ;;
        fp16|f16)     echo "f16" ;;
        bf16)         echo "bf16" ;;
        fp8|f8_e4m3)  echo "f8_e4m3" ;;
        ""|none)      echo "${LLAMA_KV_CACHE:-q8_0}" ;;
        *)            echo "${LLAMA_KV_CACHE:-q8_0}" ;;
    esac
}

llama_build_args() {
    local model_path="$1" model_id="$2" host="$3" port="$4" ctx="$5" cache="$6"
    local effort="$7" cpu_split="${8:-0}" threads="${9:-$LLAMA_THREADS}" batch="${10:-2048}" mtp="${11:-auto}"

    local meta arch experts blocks has_ple has_mtp
    meta="$(llama_gguf_inspect "$model_path")"
    IFS='|' read -r arch experts blocks has_ple has_mtp <<<"$meta"

    local kv
    kv="$(_llama_norm_kv "$cache")"
    [ "${ctx:-0}" -gt 0 ] || ctx=32768
    [ "${threads:-0}" -gt 0 ] || threads="${LLAMA_THREADS:-8}"
    [ "${batch:-0}" -gt 0 ] || batch=2048
    local tbatch="${LLAMA_THREADS_BATCH:-16}"
    local ubatch=$(( batch < 512 ? batch : 512 ))

    local args=(
        "-m" "$model_path"
        "--alias" "$model_id"
        "--host" "$host"
        "--port" "$port"
        "--threads" "$threads"
        "--threads-batch" "$tbatch"
        "--flash-attn" "on"
        "--jinja"
        "-ngl" "99"
        "-c" "$ctx"
        "-b" "$batch"
        "-ub" "$ubatch"
        "-ctk" "$kv"
        "-ctv" "$kv"
        "--load-mode" "mmap"
    )

    if [ "${cpu_split:-0}" -gt 0 ] && { [ "${experts:-0}" -gt 0 ] || [[ "${model_path,,}" == *moe* || "${model_path,,}" == *a3b* || "${model_path,,}" == *qwen4* || "${model_path,,}" == *qwen3.6* ]]; }; then
        if [ "${blocks:-0}" -gt 0 ] && [ "$cpu_split" -gt "$blocks" ]; then
            cpu_split="$blocks"
        fi
        args+=("--n-cpu-moe" "$cpu_split")
    fi

    if [ "${has_ple:-0}" = "1" ] || [[ "${model_path,,}" == *qwen4* ]]; then
        args+=("--lazy-mode" "on" "-ot" "per_layer_token_embd=CPU")
        if [ "$mtp" = "on" ] || { [ "$mtp" = "auto" ] && [ "${has_mtp:-0}" = "1" ]; }; then
            args+=("--spec-type" "draft-mtp" "--spec-draft-n-max" "2")
        fi
    fi

    if [ "$effort" = "off" ]; then
        args+=(
            "--reasoning" "off"
            "--reasoning-format" "none"
            "--temp" "0.7"
            "--top-p" "0.80"
            "--top-k" "20"
            "--presence-penalty" "1.5"
            "--repeat-penalty" "1.0"
        )
    else
        args+=(
            "--reasoning" "on"
            "--reasoning-format" "deepseek"
            "--reasoning-effort" "$effort"
            "--temp" "1.0"
            "--top-p" "0.95"
            "--top-k" "20"
            "--presence-penalty" "0.0"
            "--repeat-penalty" "1.0"
        )
    fi

    printf '%s\n' "${args[@]}"
}

start_llama() {
    local model_ref="$1" host="$2" port="$3" ctx="$4" cache="$5" effort="$6"
    local cpu_split="${7:-0}" threads="${8:-$LLAMA_THREADS}" batch="${9:-2048}" mtp="${10:-auto}" fg="${11:-0}"

    local bin
    if ! bin="$(find_llama_server)"; then
        err "llama-server no encontrado. Instálalo sin sudo con: asistenteiacode install-llama"
        return 1
    fi

    local model_path
    if ! model_path="$(resolve_gguf_path "$model_ref")"; then
        err "Archivo GGUF no encontrado: '$model_ref'"
        err "Búscalo en $LLAMA_MODELS_DIR o descárgalo con: asistenteiacode pull-gguf <repo_hf> [quant]"
        return 1
    fi
    local model_id
    model_id="$(basename "$model_path")"

    local args=()
    mapfile -t args < <(llama_build_args "$model_path" "$model_id" "$host" "$port" "$ctx" "$cache" "$effort" "$cpu_split" "$threads" "$batch" "$mtp")
    local ld_path
    ld_path="$(llama_ld_library_path)"

    # llama.cpp carga los backends dinámicos (libggml-cuda.so, libggml-cpu-*.so) desde el cwd;
    # ejecutar desde $LLAMA_DIR/lib garantiza usar CUDA aunque el proyecto esté en otro directorio.
    local lib_dir="$LLAMA_DIR/lib"
    if [ "$fg" = "1" ]; then
        log "Arrancando llama.cpp en primer plano ($model_id en http://$host:$port/v1)..."
        cd "$lib_dir" 2>/dev/null || true
        LD_LIBRARY_PATH="$ld_path" exec "$bin" "${args[@]}"
    fi

    log "Arrancando llama.cpp ($model_id, ctx=$ctx, kv=$(_llama_norm_kv "$cache"), effort=$effort, n-cpu-moe=$cpu_split)..."
    LD_LIBRARY_PATH="$ld_path" setsid bash -c 'cd "$1" 2>/dev/null || true; shift; exec "$@"' bash "$lib_dir" "$bin" "${args[@]}" >"$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    local pgid
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || echo "$pid")"
    printf '%s\n%s\n' "$pid" "$pgid" > "$PID_FILE"

    wait_for_server "$pid" "$host" "$port" 240
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        local served
        served="$(fetch_served_model_id "$host" "$port")"
        if [ -n "$served" ]; then
            ACTIVE_SERVED_MODEL="$served"
            save_active_state "$ACTIVE_BACKEND" "$ACTIVE_MODEL" "$ACTIVE_PRESET" "$host" "$port" "$ctx" "$effort" "$ACTIVE_TOOLS" "$cache" "$cpu_split" "$ACTIVE_LITERT_BACKEND" "$served" "$mtp" "${ACTIVE_VISION:-no}"
        fi
        ok "llama.cpp listo en http://${host}:${port}/v1 (modelo: ${served:-$model_id})"
        return 0
    elif [ "$rc" -eq 2 ]; then
        err "llama-server terminó con error durante la carga. Últimas líneas del log:"
        tail -n 30 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        return 1
    else
        err "Timeout esperando a llama-server. Revisa: asistenteiacode logs"
        return 1
    fi
}

llama_pull() {
    local repo="${1:-}" quant="${2:-}"
    if [ -z "$repo" ]; then
        err "Uso: asistenteiacode pull-gguf <repo_hf> [cuantizacion_o_patron]"
        err "Ej.: asistenteiacode pull-gguf unsloth/Qwen3.5-9B-GGUF UD-Q4_K_XL"
        err "     asistenteiacode pull-gguf unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS"
        return 1
    fi

    local list_out
    if ! list_out="$(python3 - "$repo" "$quant" <<'PY'
import json, sys, urllib.request
from collections import defaultdict

repo, quant = sys.argv[1], sys.argv[2]
url = f"https://huggingface.co/api/models/{repo}?blobs=true"
req = urllib.request.Request(url, headers={"User-Agent": "asistenteiacode"})
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.load(r)

files = [(s["rfilename"], int(s.get("size") or 0)) for s in (data.get("siblings") or []) if s.get("rfilename", "").endswith(".gguf")]
if not files:
    sys.stderr.write(f"No se encontraron archivos .gguf en {repo}\n")
    sys.exit(1)

if not quant:
    groups = defaultdict(list)
    for name, sz in files:
        grp = name.split("/", 1)[0] if "/" in name else name
        groups[grp].append((name, sz))
    for grp in sorted(groups):
        tot = sum(sz for _, sz in groups[grp])
        print(f"LIST|{grp}|{tot/1e9:.2f} GB ({len(groups[grp])} archivo/s)")
    sys.exit(0)

qlow = quant.lower()
matched = [(n, s) for n, s in files if qlow in n.lower()]
if not matched:
    sys.stderr.write(f"No hay coincidencia para '{quant}' en {repo}\n")
    sys.exit(2)

for name, sz in sorted(matched):
    print(f"DL|{name}|{sz}")
PY
)"; then
        err "No se pudo consultar $repo en Hugging Face."
        return 1
    fi

    if [ -z "$quant" ]; then
        echo "Cuantizaciones GGUF disponibles en $repo:"
        printf '%s\n' "$list_out" | while IFS='|' read -r _ grp desc; do
            printf "  %-28s %s\n" "$grp" "$desc"
        done
        echo
        echo "Descarga una con: asistenteiacode pull-gguf $repo <patron>"
        return 0
    fi

    mkdir -p "$LLAMA_MODELS_DIR"
    local line kind rel_name sz base dest dl_url
    while IFS= read -r line; do
        IFS='|' read -r kind rel_name sz <<<"$line"
        [ "$kind" = "DL" ] || continue
        base="$(basename "$rel_name")"
        dest="$LLAMA_MODELS_DIR/$base"
        dl_url="https://huggingface.co/${repo}/resolve/main/${rel_name}"
        if [ -s "$dest" ] && [ "$sz" -gt 0 ] && [ "$(stat -c %s "$dest" 2>/dev/null || echo 0)" -eq "$sz" ]; then
            ok "Ya existe completo: $dest"
            continue
        fi
        log "Descargando $base ($(awk -v s="$sz" 'BEGIN{printf "%.2f GB", s/1e9}')) -> $dest"
        curl -fL --connect-timeout 15 --retry 3 -C - -o "$dest" "$dl_url" || {
            err "Error descargando $dl_url"
            return 1
        }
    done <<<"$list_out"
    ok "Modelo(s) GGUF listos en $LLAMA_MODELS_DIR"
}
