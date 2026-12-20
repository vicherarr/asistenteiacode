#!/usr/bin/env bash
# Librería compartida de progreso visual (Zenity + fallback a notify-send) para lanzadores de DeepSeek Harness.

if [ -n "${_DSH_PROGRESS_SH_LOADED:-}" ]; then
    return 0
fi
_DSH_PROGRESS_SH_LOADED=1

_DSH_PROGRESS_ACTIVE=0
_DSH_PROGRESS_BACKEND="none"
_DSH_PROGRESS_TITLE="DeepSeek Harness"
_DSH_PROGRESS_ICON=""
_DSH_PROGRESS_DIR=""
_DSH_PROGRESS_FIFO=""
_DSH_PROGRESS_FD=""
_DSH_PROGRESS_PID=""
_DSH_PROGRESS_NOTIFY_ID=""
DSH_READY_URL=""

_dsh_progress_gui_available() {
    [ "${DSH_PROGRESS:-auto}" = "0" ] && return 1
    [ "${DSH_PROGRESS:-auto}" = "1" ] && return 0
    [ ! -t 1 ] && [ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]
}

_dsh_progress_zenity_escape() {
    local s="${1:-}"
    s="${s//$'\r'/ }"
    s="${s//$'\n'/ }"
    s="${s//$'\t'/ }"
    s="${s//\\/\\\\}"
    s="${s//&/&amp;}"
    s="${s//</&lt;}"
    s="${s//>/&gt;}"
    printf '%s' "$s"
}

_dsh_progress_close_fd_in_subshell() {
    if [ -n "${_DSH_PROGRESS_FD:-}" ]; then
        eval "exec ${_DSH_PROGRESS_FD}>&-" 2>/dev/null || true
    fi
}

_dsh_progress_extract_log_hint() {
    local log_file="${1:-}"
    [ -n "$log_file" ] && [ -r "$log_file" ] || return 0

    local raw="" line=""
    raw="$(
        tail -n 15 "$log_file" 2>/dev/null \
            | sed -r 's/\x1B\[[0-9;]*[A-Za-z]//g; s/\r//g' \
            | grep -Ev '^[[:space:]]*$|^[[:space:]]*[-=.*#]+[[:space:]]*$' \
            | tail -n 1 \
            || true
    )"
    [ -n "$raw" ] || return 0

    # Traducir hitos frecuentes de motores llama.cpp / Tabby / Strata a mensajes legibles
    if [[ "$raw" =~ offloaded[[:space:]]+([0-9]+/[0-9]+)[[:space:]]+layers ]]; then
        line="Cargando capas en GPU (${BASH_REMATCH[1]})..."
    elif [[ "$raw" =~ (load_tensors|loading[[:space:]]+model|Loading[[:space:]]+checkpoint|model_loader) ]]; then
        line="Cargando pesos del modelo en GPU/RAM..."
    elif [[ "$raw" =~ (kv_cache|KV[[:space:]]+cache|create_memory|allocating.*context) ]]; then
        line="Reservando memoria de contexto (KV)..."
    elif [[ "$raw" =~ (warming[[:space:]]+up|warmup) ]]; then
        line="Inicializando motor de inferencia..."
    elif [[ "$raw" =~ (HTTP[[:space:]]+server[[:space:]]+listening|server[[:space:]]+is[[:space:]]+listening|Uvicorn[[:space:]]+running|Application[[:space:]]+startup[[:space:]]+complete) ]]; then
        line="Servidor LLM listo, sincronizando..."
    else
        line="${raw#"${raw%%[![:space:]]*}"}"
        line="${line#\[*\] }"
    fi

    if [ "${#line}" -gt 72 ]; then
        line="${line:0:69}..."
    fi
    printf '%s' "$line"
}

dsh_progress_cleanup() {
    if [ -n "${_DSH_PROGRESS_FD:-}" ]; then
        eval "exec ${_DSH_PROGRESS_FD}>&-" 2>/dev/null || true
        _DSH_PROGRESS_FD=""
    fi
    if [ -n "${_DSH_PROGRESS_PID:-}" ]; then
        if kill -0 "$_DSH_PROGRESS_PID" 2>/dev/null; then
            kill "$_DSH_PROGRESS_PID" 2>/dev/null || true
            wait "$_DSH_PROGRESS_PID" 2>/dev/null || true
        fi
        _DSH_PROGRESS_PID=""
    fi
    if [ -n "${_DSH_PROGRESS_DIR:-}" ] && [ -d "$_DSH_PROGRESS_DIR" ]; then
        rm -rf "$_DSH_PROGRESS_DIR" 2>/dev/null || true
    fi
    _DSH_PROGRESS_DIR=""
    _DSH_PROGRESS_FIFO=""
    _DSH_PROGRESS_ACTIVE=0
    _DSH_PROGRESS_BACKEND="none"
    trap - EXIT INT TERM 2>/dev/null || true
}

_dsh_progress_write() {
    local payload="${1:-}"
    [ "$_DSH_PROGRESS_ACTIVE" = "1" ] && [ "$_DSH_PROGRESS_BACKEND" = "zenity" ] || return 0
    if [ -z "${_DSH_PROGRESS_PID:-}" ] || ! kill -0 "$_DSH_PROGRESS_PID" 2>/dev/null; then
        dsh_progress_cleanup
        return 0
    fi
    if ! ( trap '' PIPE; printf '%s\n' "$payload" >&"$_DSH_PROGRESS_FD" ) 2>/dev/null; then
        dsh_progress_cleanup
    fi
    return 0
}

dsh_progress_start() {
    local title="${1:-DeepSeek Harness}"
    local init_msg="${2:-Iniciando entorno...}"
    local init_pct="${3:-5}"
    local icon="${4:-$HOME/.local/share/applications/icons/deepseek-harness.png}"

    dsh_progress_cleanup

    _DSH_PROGRESS_TITLE="$title"
    _DSH_PROGRESS_NOTIFY_ID=""
    if [ -f "$icon" ]; then
        _DSH_PROGRESS_ICON="$icon"
    else
        _DSH_PROGRESS_ICON="utilities-terminal"
    fi

    _dsh_progress_gui_available || return 0

    if [ "${DSH_PROGRESS_BACKEND:-auto}" != "notify" ] && command -v zenity >/dev/null 2>&1; then
        _DSH_PROGRESS_DIR="$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/dsh-progress.XXXXXX")"
        _DSH_PROGRESS_FIFO="$_DSH_PROGRESS_DIR/fifo"
        mkfifo "$_DSH_PROGRESS_FIFO"

        # Mantener FIFO abierto brevemente en O_RDWR evita bloqueo si zenity fallase antes de leer
        local rfd="" esc_msg=""
        exec {rfd}<>"$_DSH_PROGRESS_FIFO"
        esc_msg="$(_dsh_progress_zenity_escape "$init_msg")"
        zenity --progress \
            --title="$_DSH_PROGRESS_TITLE" \
            --text="<b>${esc_msg}</b>" \
            --percentage="$init_pct" \
            --auto-close \
            --no-cancel \
            --width=480 \
            < "$_DSH_PROGRESS_FIFO" >/dev/null 2>&1 &
        _DSH_PROGRESS_PID=$!
        exec {_DSH_PROGRESS_FD}>"$_DSH_PROGRESS_FIFO"
        eval "exec ${rfd}>&-" 2>/dev/null || true

        sleep 0.12
        if kill -0 "$_DSH_PROGRESS_PID" 2>/dev/null; then
            _DSH_PROGRESS_BACKEND="zenity"
            _DSH_PROGRESS_ACTIVE=1
            trap 'dsh_progress_cleanup' EXIT INT TERM
            dsh_progress_step "$init_pct" "$init_msg"
            return 0
        fi
        dsh_progress_cleanup
    fi

    if command -v notify-send >/dev/null 2>&1; then
        _DSH_PROGRESS_BACKEND="notify"
        _DSH_PROGRESS_ACTIVE=1
        trap 'dsh_progress_cleanup' EXIT INT TERM
        dsh_progress_step "$init_pct" "$init_msg"
    fi
    return 0
}

dsh_progress_step() {
    local pct="${1:-0}"
    local heading="${2:-Procesando...}"
    local detail="${3:-}"

    [ "$_DSH_PROGRESS_ACTIVE" = "1" ] || return 0
    [ "$pct" -lt 0 ] 2>/dev/null && pct=0 || true
    [ "$pct" -gt 99 ] 2>/dev/null && pct=99 || true

    if [ "$_DSH_PROGRESS_BACKEND" = "zenity" ]; then
        local h_esc d_esc
        h_esc="$(_dsh_progress_zenity_escape "$heading")"
        if [ -n "$detail" ]; then
            d_esc="$(_dsh_progress_zenity_escape "$detail")"
            _dsh_progress_write "# <b>${h_esc}</b>\n<small>${d_esc}</small>"
        else
            _dsh_progress_write "# <b>${h_esc}</b>"
        fi
        _dsh_progress_write "$pct"
    elif [ "$_DSH_PROGRESS_BACKEND" = "notify" ] && command -v notify-send >/dev/null 2>&1; then
        local body="$heading" nid=""
        [ -n "$detail" ] && body="${heading} — ${detail}"
        local args=(-u normal -t 0 -p -i "$_DSH_PROGRESS_ICON" -a "DeepSeek Harness" -h "int:value:${pct}")
        [ -n "${_DSH_PROGRESS_NOTIFY_ID:-}" ] && args+=(-r "$_DSH_PROGRESS_NOTIFY_ID")
        nid="$(notify-send "${args[@]}" "$_DSH_PROGRESS_TITLE" "$body" 2>/dev/null || true)"
        [ -n "$nid" ] && _DSH_PROGRESS_NOTIFY_ID="$nid"
    fi
    return 0
}

dsh_progress_fail() {
    local err_title="${1:-$_DSH_PROGRESS_TITLE: error}"
    local err_msg="${2:-Ha ocurrido un error durante el arranque.}"
    local log_file="${3:-}"
    local log_tail="" body=""

    dsh_progress_cleanup

    if [ -n "$log_file" ] && [ -r "$log_file" ]; then
        log_tail="$(
            sed -r 's/\x1B\[[0-9;]*[A-Za-z]//g; s/\r//g' "$log_file" 2>/dev/null \
                | grep -v '^[[:space:]]*$' \
                | tail -n 8 \
                || true
        )"
    fi

    if [ -n "$log_tail" ]; then
        body="${err_msg}"$'\n\n'"Últimas líneas del log (${log_file}):"$'\n'"${log_tail}"
    else
        body="$err_msg"
    fi

    echo "[x] ${err_title}: ${err_msg}" >&2
    if _dsh_progress_gui_available; then
        if command -v notify-send >/dev/null 2>&1; then
            local args=(-u critical -i dialog-error -a "DeepSeek Harness")
            [ -n "${_DSH_PROGRESS_NOTIFY_ID:-}" ] && args+=(-r "$_DSH_PROGRESS_NOTIFY_ID")
            notify-send "${args[@]}" "$err_title" "$err_msg" >/dev/null 2>&1 || true
        fi
        if command -v zenity >/dev/null 2>&1; then
            zenity --error \
                --title="$err_title" \
                --text="$body" \
                --no-markup \
                --ellipsize \
                --width=520 \
                --icon=dialog-error \
                </dev/null >/dev/null 2>&1 || true
        fi
    fi
    return 0
}

dsh_progress_done() {
    if [ "$_DSH_PROGRESS_ACTIVE" = "1" ]; then
        if [ "$_DSH_PROGRESS_BACKEND" = "zenity" ]; then
            local t_esc
            t_esc="$(_dsh_progress_zenity_escape "$_DSH_PROGRESS_TITLE")"
            _dsh_progress_write "# <b>${t_esc}</b>\n<small>Abriendo aplicación...</small>"
            _dsh_progress_write "100"
            if [ -n "${_DSH_PROGRESS_FD:-}" ]; then
                eval "exec ${_DSH_PROGRESS_FD}>&-" 2>/dev/null || true
                _DSH_PROGRESS_FD=""
            fi
            if [ -n "${_DSH_PROGRESS_PID:-}" ]; then
                local i=0
                while [ "$i" -lt 6 ] && kill -0 "$_DSH_PROGRESS_PID" 2>/dev/null; do
                    sleep 0.05
                    i=$((i + 1))
                done
            fi
        elif [ "$_DSH_PROGRESS_BACKEND" = "notify" ] && command -v notify-send >/dev/null 2>&1; then
            local args=(-u low -t 2500 -i "$_DSH_PROGRESS_ICON" -a "DeepSeek Harness")
            [ -n "${_DSH_PROGRESS_NOTIFY_ID:-}" ] && args+=(-r "$_DSH_PROGRESS_NOTIFY_ID")
            notify-send "${args[@]}" "$_DSH_PROGRESS_TITLE" "Listo — abriendo aplicación..." >/dev/null 2>&1 || true
        fi
    fi
    dsh_progress_cleanup
    return 0
}

dsh_progress_run_logged() {
    local pct_start="${1:-10}"
    local pct_end="${2:-75}"
    local label="${3:-Ejecutando...}"
    local log_file="${4:-/tmp/dsh-progress.log}"
    shift 4
    [ "${1:-}" = "--" ] && shift

    mkdir -p "$(dirname "$log_file")"

    if [ "$_DSH_PROGRESS_ACTIVE" != "1" ]; then
        local rc=0
        if [ -t 1 ]; then
            "$@" 2>&1 | tee -a "$log_file"
            rc="${PIPESTATUS[0]}"
        else
            "$@" >> "$log_file" 2>&1 || rc=$?
        fi
        return "$rc"
    fi

    : > "$log_file"
    (
        _dsh_progress_close_fd_in_subshell
        "$@"
    ) >> "$log_file" 2>&1 </dev/null &
    local cmd_pid=$!

    local started_at="$SECONDS"
    local span=$((pct_end - pct_start))
    local max_pct="$pct_end"
    [ "$max_pct" -gt "$pct_start" ] && max_pct=$((pct_end - 1))
    local elapsed=0 pct="$pct_start" detail="" last_pct=-1 last_detail=""
    local last_notify_tick=-10

    while kill -0 "$cmd_pid" 2>/dev/null; do
        elapsed=$((SECONDS - started_at))
        if [ "$span" -gt 1 ]; then
            pct=$((pct_start + (span - 1) * elapsed / (elapsed + 18)))
            [ "$pct" -gt "$max_pct" ] && pct="$max_pct"
        fi
        detail="$(_dsh_progress_extract_log_hint "$log_file")"
        [ -n "$detail" ] || detail="Procesando..."

        if [ "$_DSH_PROGRESS_BACKEND" = "zenity" ]; then
            dsh_progress_step "$pct" "${label} (${elapsed}s)" "$detail"
            sleep 0.4
        else
            if [ "$((elapsed - last_notify_tick))" -ge 2 ] || [ "$detail" != "$last_detail" ] || [ "$pct" != "$last_pct" ]; then
                dsh_progress_step "$pct" "${label} (${elapsed}s)" "$detail"
                last_notify_tick="$elapsed"
                last_detail="$detail"
                last_pct="$pct"
            fi
            sleep 0.6
        fi
    done

    local rc=0
    wait "$cmd_pid" || rc=$?
    if [ "$rc" -eq 0 ]; then
        dsh_progress_step "$pct_end" "$label" "Completado"
    fi
    return "$rc"
}

dsh_progress_find_live_url() {
    local primary_log="${1:-}"
    local url="" f="" fallback_url=""
    local files=()
    [ -n "$primary_log" ] && files+=("$primary_log")
    while IFS= read -r f; do
        [ -n "$f" ] && [ "$f" != "$primary_log" ] && files+=("$f")
    done < <(ls -1t "$HOME/.local/share/dsh/"{android-studio,web,game-studio,cad-studio}.log "$HOME/.local/share/dsh/"uncensored-*.log 2>/dev/null || true)

    for f in "${files[@]}"; do
        [ -f "$f" ] || continue
        url="$(grep -oE 'http://127\.0\.0\.1:3080/\?token=[^[:space:]]+' "$f" 2>/dev/null | tail -n 1 || true)"
        [ -n "$url" ] || continue
        [ -n "$fallback_url" ] || fallback_url="$url"
        if curl -sfL --max-time 1 "$url" >/dev/null 2>&1; then
            printf '%s' "$url"
            return 0
        fi
    done
    printf '%s' "${fallback_url:-http://127.0.0.1:3080}"
}

dsh_progress_launch_and_wait() {
    local pct_start="${1:-80}"
    local pct_end="${2:-98}"
    local profile="${3:-web}"
    local dsh_bin="${4:-dsh}"
    local log_file="${5:-$HOME/.local/share/dsh/${profile}.log}"
    local wait_label="${6:-Iniciando interfaz DeepSeek Harness...}"
    shift 6
    [ "${1:-}" = "--" ] && shift

    mkdir -p "$(dirname "$log_file")"
    DSH_READY_URL=""

    local dsh_spawned=0 dsh_pid=""
    if ! ss -ltn 2>/dev/null | grep -q ':3080 ' \
        && ! pgrep -f "(^|/)dsh[[:space:]]+.*--profile[[:space:]]+${profile}([[:space:]]|$)" >/dev/null 2>&1 \
        && ! { [ "$profile" = "web" ] && pgrep -f "(^|/)dsh[[:space:]]+web([[:space:]]|$)" >/dev/null 2>&1; }; then
        : > "$log_file"
        (
            _dsh_progress_close_fd_in_subshell
            if [ "${DSH_USE_WEB_SUBCOMMAND:-0}" = "1" ]; then
                exec setsid "$dsh_bin" web --no-open "$@" >> "$log_file" 2>&1 </dev/null
            else
                exec setsid "$dsh_bin" --profile "$profile" --no-open "$@" >> "$log_file" 2>&1 </dev/null
            fi
        ) &
        dsh_pid=$!
        dsh_spawned=1
    fi

    local started_at="$SECONDS"
    local i=0 pct="$pct_start" elapsed=0 dsh_url="" detail=""
    while [ "$i" -lt 60 ]; do
        if [ "$dsh_spawned" = "1" ]; then
            dsh_url="$(grep -oE 'http://127\.0\.0\.1:3080/\?token=[^[:space:]]+' "$log_file" 2>/dev/null | tail -n 1 || true)"
            if [ -n "$dsh_url" ] && curl -sfL --max-time 1 "$dsh_url" >/dev/null 2>&1; then
                break
            fi
            if [ -n "$dsh_pid" ] && ! kill -0 "$dsh_pid" 2>/dev/null; then
                sleep 0.2
                if ! ss -ltn 2>/dev/null | grep -q ':3080 '; then
                    dsh_progress_fail "$_DSH_PROGRESS_TITLE: error" "El servidor web de DeepSeek Harness (:3080) se detuvo al iniciar." "$log_file"
                    return 1
                fi
            fi
        else
            dsh_url="$(dsh_progress_find_live_url "$log_file")"
            if curl -sfL --max-time 1 "$dsh_url" >/dev/null 2>&1; then
                break
            fi
        fi

        elapsed=$((SECONDS - started_at))
        pct=$((pct_start + (pct_end - pct_start) * (i + 1) / 30))
        [ "$pct" -gt "$pct_end" ] && pct="$pct_end"
        detail="$(_dsh_progress_extract_log_hint "$log_file")"
        [ -n "$detail" ] || detail="Esperando servidor web en http://127.0.0.1:3080..."
        dsh_progress_step "$pct" "${wait_label} (${elapsed}s)" "$detail"
        sleep 0.5
        i=$((i + 1))
    done

    if [ "$dsh_spawned" = "1" ] && ! ss -ltn 2>/dev/null | grep -q ':3080 '; then
        dsh_progress_fail "$_DSH_PROGRESS_TITLE: tiempo agotado" "DeepSeek Harness no respondió en :3080 tras esperar 30s." "$log_file"
        return 1
    fi

    if [ -z "$dsh_url" ]; then
        dsh_url="$(dsh_progress_find_live_url "$log_file")"
    fi
    DSH_READY_URL="$dsh_url"
    return 0
}

dsh_progress_open_url() {
    local prefer_webapp="${1:-1}"
    local url="${2:-$DSH_READY_URL}"
    dsh_progress_done
    if [ "$prefer_webapp" = "1" ] && command -v omarchy-launch-webapp >/dev/null 2>&1; then
        exec omarchy-launch-webapp "$url"
    else
        exec xdg-open "$url"
    fi
}
