#!/usr/bin/env bash
# Gestión de TabbyAPI / ExLlamaV3 aislado por --config para asistenteiacode.

tabby_installed() {
    [ -x "$TABBY_DIR/venv/bin/python" ] && [ -f "$TABBY_DIR/main.py" ]
}

exllamav3_version() {
    tabby_installed || return 1
    "$TABBY_DIR/venv/bin/python" -c "import importlib.metadata; print(importlib.metadata.version('exllamav3'))" 2>/dev/null
}

write_tabby_config() {
    local model_name="$1" host="$2" port="$3" ctx="$4" cache_mode="$5" vision="$6"
    local tool_fmt="$7" effort="$8" cpu_split="${9:-0}" cpu_threads="${10:-0}"
    local max_batch="${11:-0}" reserve_mib="${12:-96}"
    local vbool=false tkind tvars_block="" rbudget=0 max_out=4096

    [ "$vision" = "yes" ] && vbool=true
    tkind="$(infer_thinking_kind "$model_name")"
    if [ "${ctx:-0}" -ge 8192 ]; then
        max_out=$(( ctx / 8 ))
        [ "$max_out" -lt 4096 ] && max_out=4096
        [ "$max_out" -gt 16384 ] && max_out=16384
    fi
    rbudget="$(effort_reasoning_budget "$effort" "$max_out")"

    if [ "$tkind" = "qwen4" ]; then
        tvars_block="  template_vars_default:
    reasoning_effort: $effort"
    elif [ "$tkind" = "qwen3" ]; then
        if [ "$effort" = "off" ]; then
            tvars_block="  template_vars_default:
    enable_thinking: false"
        else
            tvars_block="  template_vars_default:
    enable_thinking: true"
        fi
    fi

    local chunk_size="${TABBY_CHUNK_SIZE:-1024}"
    local sysmem_rec="${TABBY_SYSMEM_RECURRENT_MB:-256}"
    local sysmem_kv="${TABBY_SYSMEM_KV_MB:-256}"
    local sysmem_mm="${TABBY_SYSMEM_MULTIMODAL_MB:-64}"
    local embed_disk="${TABBY_EMBED_STREAM_FROM_DISK:-true}"
    local rec_ckpt_pp="${TABBY_RECURRENT_CKPT_PP:-0}"
    local disk_dir="${TABBY_DISK_CACHE_DIR:-}"
    local disk_size_mb="${TABBY_DISK_CACHE_SIZE_MB:-20480}"
    local disk_ckpt_iv="${TABBY_DISK_CACHE_CKPT_INTERVAL:-8192}"

    # Sin visión: reaprovecha los ~600 MiB de RAM/VRAM liberados del codificador visual
    # para duplicar caché de prefijos en RAM (512/512 MiB) y acelerar prefill (chunk_size=2048 en <=128K MoE).
    if [ "$vbool" = "false" ]; then
        if [ "${ASISTENTEIACODE_TABBY_SYSMEM_RECURRENT_MB+x}" != "x" ] && [ "${sysmem_rec:-0}" -gt 0 ] && [ "${sysmem_rec:-0}" -lt 512 ]; then
            sysmem_rec=512
        fi
        if [ "${ASISTENTEIACODE_TABBY_SYSMEM_KV_MB+x}" != "x" ] && [ "${sysmem_kv:-0}" -gt 0 ] && [ "${sysmem_kv:-0}" -lt 512 ]; then
            sysmem_kv=512
        fi
        if [ "${ASISTENTEIACODE_TABBY_CHUNK_SIZE+x}" != "x" ] && [ "${cpu_split:-0}" -gt 0 ] && [ "${ctx:-0}" -lt 196608 ]; then
            chunk_size=2048
        fi
    fi

    if [ "${ctx:-0}" -ge 196608 ]; then
        [ "${ASISTENTEIACODE_TABBY_CHUNK_SIZE:-}" = "" ] && chunk_size=512
        [ "${rec_ckpt_pp:-0}" -le 0 ] && rec_ckpt_pp=32768
        [ "${ASISTENTEIACODE_TABBY_DISK_CACHE_CKPT_INTERVAL:-}" = "" ] && disk_ckpt_iv=16384
    elif [ "${ctx:-0}" -ge 98304 ]; then
        [ "${rec_ckpt_pp:-0}" -le 0 ] && rec_ckpt_pp=16384
    elif [ "${ctx:-0}" -ge 49152 ]; then
        [ "${rec_ckpt_pp:-0}" -le 0 ] && rec_ckpt_pp=8192
    else
        [ "${rec_ckpt_pp:-0}" -le 0 ] && rec_ckpt_pp=4096
        [ "${ASISTENTEIACODE_TABBY_DISK_CACHE_CKPT_INTERVAL:-}" = "" ] && disk_ckpt_iv=4096
    fi

    local use_disk_cache=0
    if [ -n "$disk_dir" ] && [ "${ctx:-0}" -ge 32768 ]; then
        use_disk_cache=1
        mkdir -p "$disk_dir" 2>/dev/null || true
        [ "${sysmem_kv:-0}" -lt 256 ] && sysmem_kv=256
    fi

    local cache_yaml="$cache_mode"
    case "$cache_yaml" in *,*) cache_yaml="\"$cache_yaml\"" ;; esac

    mkdir -p "$STATE_DIR"
    {
        cat <<YAML
# Generado automáticamente por asistenteiacode (no editar a mano).
network:
  host: $host
  port: $port
  disable_auth: true
  disable_request_streaming: false

logging:
  log_prompt: false
  log_generation_params: false
  log_requests: false

model:
  model_dir: $TABBY_DIR/models
  model_name: $model_name
  max_seq_len: $ctx
  cache_size: $ctx
  cache_mode: $cache_yaml
  chunk_size: $chunk_size
  gpu_split_auto: true
  autosplit_reserve: [$reserve_mib]
  inline_model_loading: false
  vision: $vbool
YAML
        if [ "$vbool" = "true" ]; then
            echo "  vision_offload: true"
        fi
        cat <<YAML
  tool_format: $tool_fmt
  reasoning: true
  reasoning_start_token: auto
  reasoning_end_token: auto
  start_in_reasoning: auto
YAML
        if [ -f "$TABBY_DIR/models/$model_name/ngram_embedding.safetensors" ]; then
            echo "  ngram_ram: false"
        fi
        if [ "$embed_disk" = "true" ] && { [ -f "$TABBY_DIR/models/$model_name/ngram_embedding.safetensors" ] || [ "${cpu_split:-0}" -gt 0 ]; }; then
            echo "  embed_stream_from_disk: true"
        fi
        if [ "${max_batch:-0}" -gt 0 ]; then
            echo "  max_batch_size: $max_batch"
        fi
        if [ "${cpu_split:-0}" -gt 0 ]; then
            echo "  cpu_moe_split_experts: $cpu_split"
            [ "${cpu_threads:-0}" -gt 0 ] && echo "  cpu_moe_threads: $cpu_threads"
            echo "  cpu_moe_pinned_arena: false"
        fi
        if [ "${rbudget:-0}" -gt 0 ]; then
            echo "  reasoning_budget_tokens: $rbudget"
        fi
        echo "  recurrent_checkpoint_interval_pp: $rec_ckpt_pp"
        [ -n "$tvars_block" ] && printf '%s\n' "$tvars_block"

        cat <<YAML

memory:
  sysmem_recurrent_cache: $sysmem_rec
  sysmem_kv_cache: $sysmem_kv
YAML
        if [ "$use_disk_cache" = "1" ]; then
            cat <<YAML
  disk_cache_dir: $disk_dir
  disk_cache_size: $disk_size_mb
  disk_cache_flush_on_idle: true
  disk_cache_checkpoint_interval: $disk_ckpt_iv
YAML
        fi
        if [ "$vbool" = "true" ]; then
            echo "  sysmem_multimodal_cache: $sysmem_mm"
        fi
        cat <<YAML

sampling:
  temperature:
    override: 0.6
  top_p:
    override: 0.95
  min_p:
    override: 0.05
  repetition_penalty:
    override: 1.02

developer:
  unsafe_launch: false
YAML
    } > "$STATE_DIR/tabby-coding.yml"
}

start_tabby() {
    local model_name="$1" host="$2" port="$3" ctx="$4" cache_mode="$5" vision="$6"
    local tool_fmt="$7" effort="$8" cpu_split="${9:-0}" cpu_threads="${10:-0}"
    local max_batch="${11:-0}" reserve_mib="${12:-96}" fg="${13:-0}"

    if ! tabby_installed; then
        err "TabbyAPI no encontrado en $TABBY_DIR."
        return 1
    fi
    if ! model_present_tabby "$model_name"; then
        err "Modelo no descargado en $TABBY_DIR/models/$model_name"
        if [ "$model_name" = "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" ]; then
            err "Descárgalo con: asistenteiacode pull turboderp/Qwen4-35B-A3B-exl3 2.17bpw_h3_ng8"
        fi
        return 1
    fi

    write_tabby_config "$model_name" "$host" "$port" "$ctx" "$cache_mode" "$vision" \
        "$tool_fmt" "$effort" "$cpu_split" "$cpu_threads" "$max_batch" "$reserve_mib"

    local cuda_alloc_conf="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}}"

    if [ "$fg" = "1" ]; then
        log "Arrancando TabbyAPI en primer plano ($model_name en http://$host:$port/v1)..."
        cd "$TABBY_DIR" || return 1
        exec env PYTORCH_ALLOC_CONF="$cuda_alloc_conf" \
            "$TABBY_DIR/venv/bin/python" "$TABBY_DIR/main.py" --config "$STATE_DIR/tabby-coding.yml"
    fi

    log "Arrancando TabbyAPI ($model_name, ctx=$ctx, cache=$cache_mode, effort=$effort, split=$cpu_split, reserve=${reserve_mib}MiB)..."
    (
        cd "$TABBY_DIR" || exit 1
        exec env PYTORCH_ALLOC_CONF="$cuda_alloc_conf" \
            setsid "$TABBY_DIR/venv/bin/python" "$TABBY_DIR/main.py" \
            --config "$STATE_DIR/tabby-coding.yml" >"$LOG_FILE" 2>&1 < /dev/null
    ) &
    local pid=$!
    # En setsid dentro de subshell, localizamos el PID real del proceso python.
    sleep 0.3
    local real_pid="" pgid=""
    real_pid="$(pgrep -n -f "$STATE_DIR/tabby-coding\.yml" 2>/dev/null || echo "$pid")"
    pgid="$(ps -o pgid= -p "$real_pid" 2>/dev/null | tr -d '[:space:]' || echo "$real_pid")"
    printf '%s\n%s\n' "$real_pid" "$pgid" > "$PID_FILE"

    wait_for_server "$real_pid" "$host" "$port" 240
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        ok "TabbyAPI listo en http://${host}:${port}/v1 (modelo: $model_name)"
        return 0
    elif [ "$rc" -eq 2 ]; then
        err "TabbyAPI terminó con error durante la carga. Últimas líneas del log:"
        tail -n 30 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        return 1
    else
        err "Timeout esperando a TabbyAPI. Revisa: asistenteiacode logs"
        return 1
    fi
}

tabby_pull() {
    local repo="${1:-}" rev="${2:-}"
    if [ -z "$repo" ]; then
        err "Uso: asistenteiacode pull <repo_hf> [rama_bpw]"
        err "Ej.: asistenteiacode pull turboderp/Qwen4-35B-A3B-exl3 2.17bpw_h3_ng8"
        return 1
    fi
    if ! tabby_installed; then
        err "TabbyAPI no encontrado en $TABBY_DIR."
        return 1
    fi
    case "$repo" in */*) : ;; *) repo="turboderp/$repo" ;; esac

    if [ -z "$rev" ]; then
        log "Consultando ramas disponibles en $repo..."
        "$TABBY_DIR/venv/bin/python" - "$repo" <<'PY'
import sys
from huggingface_hub import HfApi
api, repo = HfApi(), sys.argv[1]
refs = api.list_repo_refs(repo)
for b in refs.branches:
    info = api.model_info(repo, revision=b.name, files_metadata=True)
    sibs = info.siblings or []
    tot = sum((getattr(f, "size", None) or 0) for f in sibs)
    if tot == 0:
        continue
    ngram = sum((getattr(f, "size", None) or 0) for f in sibs if "ngram" in f.rfilename.lower())
    core = tot - ngram
    extra = f" (pesos: {core/1024**3:.2f} GiB + ngram SSD: {ngram/1024**3:.2f} GiB)" if ngram else ""
    print(f"  {b.name:<18} {tot/1024**3:6.2f} GiB{extra}")
PY
        return 0
    fi

    local base="${repo##*/}" dir
    case "$rev" in main|"") dir="$base"; rev="main" ;; *) dir="${base}-${rev}" ;; esac
    if model_present_tabby "$dir"; then
        ok "Ya está descargado: $TABBY_DIR/models/$dir"
        return 0
    fi

    log "Descargando $repo@$rev -> $TABBY_DIR/models/$dir ..."
    "$TABBY_DIR/venv/bin/python" - "$repo" "$rev" "$TABBY_DIR/models/$dir" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
print("Descarga completada:", sys.argv[3])
PY
    model_present_tabby "$dir" || { err "No se encontraron pesos válidos tras la descarga."; return 1; }
    ok "Modelo listo: $dir"
}

tabby_upgrade_exllama() {
    if ! tabby_installed; then
        err "TabbyAPI no encontrado en $TABBY_DIR."
        return 1
    fi
    local cur_ver rb_dir sha
    cur_ver="$(exllamav3_version 2>/dev/null || echo 'desconocida')"
    log "Versión actual de exllamav3: $cur_ver"

    rb_dir="$ASISTENTEIA_DIR/exllama/rollback/before-1.7.0"
    if [ ! -d "$rb_dir" ]; then
        mkdir -p "$rb_dir"
        sha="$(git -C "$TABBY_DIR" rev-parse HEAD 2>/dev/null || echo '')"
        git -C "$TABBY_DIR" branch -f backup-before-1.7.0 HEAD >/dev/null 2>&1 || true
        printf '%s\n' "$sha" > "$rb_dir/tabbyapi-commit-before.txt"
        "$TABBY_DIR/venv/bin/pip" freeze > "$rb_dir/pip-freeze-before.txt"
        cat > "$rb_dir/rollback.sh" <<RB
#!/usr/bin/env bash
set -euo pipefail
TABBY="$TABBY_DIR"
SHA="\$(cat "$rb_dir/tabbyapi-commit-before.txt")"
[ -n "\$SHA" ] && git -C "\$TABBY" checkout "\$SHA" || true
"\$TABBY/venv/bin/pip" install -r "$rb_dir/pip-freeze-before.txt"
RB
        chmod +x "$rb_dir/rollback.sh"
        ok "Respaldo de rollback guardado en $rb_dir"
    fi

    stop_server
    if pgrep -f "$TABBY_DIR/main\.py" >/dev/null 2>&1; then
        err "Hay otra instancia de TabbyAPI corriendo (probablemente AsistenteIA). Párala antes de actualizar."
        return 1
    fi

    log "Actualizando TabbyAPI (origin/main) y exllamav3 [cu12]..."
    git -C "$TABBY_DIR" fetch --depth 1 origin main || return 1
    git -C "$TABBY_DIR" reset --hard FETCH_HEAD || return 1
    ( cd "$TABBY_DIR" && "$TABBY_DIR/venv/bin/pip" install -U -e '.[cu12]' ) || return 1

    ok "Actualización completada. Nueva versión exllamav3: $(exllamav3_version)"
}
