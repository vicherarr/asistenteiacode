#!/usr/bin/env bash
# Ciclo de vida del servidor OpenAI-compatible para modelos LiteRT (.litertlm).

litert_installed() {
    [ -x "$LITERT_PYTHON" ]
}

start_litert() {
    local model_ref="$1" host="$2" port="$3" ctx="$4" backend="${5:-gpu}" fg="${6:-0}"
    local model_path model_id

    if ! litert_installed; then
        err "Intérprete LiteRT no encontrado en $LITERT_PYTHON"
        return 1
    fi

    if ! model_path="$(resolve_litert_path "$model_ref")"; then
        err "Modelo LiteRT no encontrado: $model_ref (buscado en $LITERT_MODELS_DIR)"
        return 1
    fi
    model_id="$(basename "$model_path")"

    if [ "$fg" = "1" ]; then
        log "Arrancando LiteRT en primer plano ($model_id, backend=$backend, http://$host:$port/v1)..."
        exec "$LITERT_PYTHON" "$PROJECT_DIR/server/litert_openai_server.py" \
            --model-path "$model_path" --model-id "$model_id" \
            --host "$host" --port "$port" --backend "$backend" --ctx "$ctx"
    fi

    log "Arrancando servidor LiteRT ($model_id, backend=$backend, ctx=$ctx)..."
    setsid "$LITERT_PYTHON" "$PROJECT_DIR/server/litert_openai_server.py" \
        --model-path "$model_path" --model-id "$model_id" \
        --host "$host" --port "$port" --backend "$backend" --ctx "$ctx" \
        >"$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    local pgid
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || echo "$pid")"
    printf '%s\n%s\n' "$pid" "$pgid" > "$PID_FILE"

    wait_for_server "$pid" "$host" "$port" 120
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        ok "LiteRT listo en http://${host}:${port}/v1 (modelo: $model_id, backend: $backend)"
        return 0
    elif [ "$rc" -eq 2 ]; then
        err "LiteRT terminó con error al cargar. Últimas líneas del log:"
        tail -n 30 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        return 1
    else
        err "Timeout esperando a LiteRT. Revisa: asistenteiacode logs"
        return 1
    fi
}
