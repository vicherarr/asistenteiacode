#!/usr/bin/env bash
# Integración con FreeLLMAPI: gateway local OpenAI-compatible en :3001/v1
# (https://github.com/tashfeenahmed/freellmapi).
#
# Añade el provider `freellmapi` a DeepSeek Harness (~/.dsh/settings.yaml) y a
# OpenCode (~/.config/opencode/opencode.json) con el catálogo de modelos listos
# que expone el propio FreeLLMAPI en /v1/models?available=true.

freellm_base_url() {
    local u="${FREELLMAPI_URL:-http://127.0.0.1:3001/v1}"
    u="${u%/}"
    case "$u" in
        */v1) printf '%s\n' "$u" ;;
        *)    printf '%s/v1\n' "$u" ;;
    esac
}

freellm_root_url() {
    local u
    u="$(freellm_base_url)"
    printf '%s\n' "${u%/v1}"
}

freellm_project_dir() {
    printf '%s\n' "${FREELLMAPI_DIR:-$HOME/develop/freellm}"
}

freellm_launcher() {
    local d
    d="$(freellm_project_dir)"
    printf '%s/freellm-local.sh\n' "${d%/}"
}

freellm_ctl() {
    local launcher
    launcher="$(freellm_launcher)"
    if [ ! -x "$launcher" ]; then
        err "No se encontró el lanzador: $launcher"
        echo "Define FREELLMAPI_DIR en $ENV_FILE apuntando a la carpeta del proyecto FreeLLMAPI." >&2
        return 1
    fi
    "$launcher" "$@"
}

freellm_start()  { freellm_ctl start; }
freellm_stop()   { freellm_ctl stop; }
freellm_restart() { freellm_ctl restart; }
freellm_logs()   { freellm_ctl logs "$@"; }

# Garantiza que el gateway esté arrancado (lo arranca si hace falta).
freellm_ensure_running() {
    if freellm_health >/dev/null 2>&1; then
        return 0
    fi
    if [ "${ASISTENTEIACODE_FREELLMAPI_AUTOSTART:-1}" = "0" ]; then
        err "FreeLLMAPI no está corriendo (autoarranque desactivado con ASISTENTEIACODE_FREELLMAPI_AUTOSTART=0)."
        return 1
    fi
    log "FreeLLMAPI no está corriendo; arrancándolo..."
    freellm_start || return 1
    freellm_health
}

freellm_require_config() {
    if [ -z "${FREELLMAPI_API_KEY:-}" ]; then
        err "FREELLMAPI_API_KEY no está definida. Añádela a $ENV_FILE:"
        echo "  FREELLMAPI_URL=$(freellm_base_url)" >&2
        echo "  FREELLMAPI_API_KEY=freellmapi-..." >&2
        return 1
    fi
}

freellm_health() {
    freellm_require_config || return 1
    local root
    root="$(freellm_root_url)"
    if ! curl -fsS --max-time 5 "$root/api/ping" >/dev/null 2>&1; then
        err "FreeLLMAPI no responde en $root/v1."
        echo "Arranca el gateway con:  asistenteiacode freellm start   (o: freellm-local)" >&2
        return 1
    fi
    return 0
}

# Emite TSV: id<TAB>nombre<TAB>contexto<TAB>tools(0/1)
freellm_models_tsv() {
    freellm_require_config || return 1
    local base json
    base="$(freellm_base_url)"
    json="$(curl -fsS --max-time 20 "$base/models?available=true" \
        -H "Authorization: Bearer $FREELLMAPI_API_KEY")" || {
        err "No se pudo leer el catálogo de FreeLLMAPI ($base/models)."
        return 1
    }
    printf '%s' "$json" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception as exc:
    sys.stderr.write(f"Catálogo inválido: {exc}\n")
    sys.exit(1)
arr = d.get("data") if isinstance(d, dict) else d
for m in arr or []:
    mid = str(m.get("id") or "").strip()
    if not mid:
        continue
    name = " ".join(str(m.get("name") or mid).split())
    ctx = m.get("context_window") or m.get("context_length") or m.get("max_context_window") or 0
    try:
        ctx = int(ctx)
    except Exception:
        ctx = 0
    sp = m.get("supported_parameters")
    if isinstance(sp, list):
        tools = 1 if "tools" in sp else 0
    else:
        tools = 1
    print("\t".join([mid, name, str(ctx), str(tools)]))
'
}

_freellm_backup() {
    local f="$1"
    [ -f "$f" ] || return 0
    [ -f "${f}.bak-freellm.orig" ] || cp "$f" "${f}.bak-freellm.orig"
    cp "$f" "${f}.bak-freellm"
}

# ── DeepSeek Harness ───────────────────────────────────────────────────────
freellm_sync_dsh() {
    local set_default=0 dry_run=0 quiet=0 model="$FREELLMAPI_DEFAULT_MODEL" tsv
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --set-default) set_default=1; shift ;;
            --dry-run)     dry_run=1; shift ;;
            --quiet|-q)    quiet=1; shift ;;
            --model)       model="${2:-}"; shift 2 ;;
            --model=*)     model="${1#*=}"; shift ;;
            *) warn "Opción ignorada en freellm sync dsh: $1"; shift ;;
        esac
    done

    freellm_health || return 1
    tsv="$(freellm_models_tsv)" || return 1
    [ -n "$tsv" ] || { err "FreeLLMAPI no devolvió ningún modelo listo."; return 1; }

    if [ "$set_default" = "1" ] && ! printf '%s\n' "$tsv" | cut -f1 | grep -Fxq -- "$model"; then
        warn "El modelo '$model' no está listo en FreeLLMAPI; se usará el primero del catálogo."
        model="$(printf '%s\n' "$tsv" | head -n1 | cut -f1)"
    fi

    if [ "$dry_run" = "0" ]; then
        mkdir -p "$(dirname "$DSH_SETTINGS")"
        _freellm_backup "$DSH_SETTINGS"
    fi

    local out
    out="$(FREELLM_TSV="$tsv" python3 - "$DSH_SETTINGS" "$(freellm_base_url)" "$FREELLMAPI_API_KEY" "$model" "$set_default" "$dry_run" <<'PY'
import os, pathlib, re, sys, yaml

cfg_path = pathlib.Path(sys.argv[1])
base_url = sys.argv[2]
api_key = sys.argv[3]
target_id = sys.argv[4]
set_default = sys.argv[5] == "1"
dry_run = sys.argv[6] == "1"
rows = [ln.split("\t") for ln in os.environ.get("FREELLM_TSV", "").splitlines() if ln.strip()]


class Yaml12Loader(yaml.SafeLoader):
    pass


Yaml12Loader.yaml_implicit_resolvers = {
    k: [(tag, pat) for tag, pat in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
# Re-register YAML 1.2 booleans (only true/false), so off/on/yes/no stay strings.
Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


class Yaml12Dumper(yaml.SafeDumper):
    pass


def _str_representer(dumper, value):
    if value.lower() in ("off", "on", "yes", "no", "y", "n", "true", "false"):
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"')
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


Yaml12Dumper.add_representer(str, _str_representer)

if cfg_path.exists():
    data = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=Yaml12Loader) or {}
else:
    data = {}
if not isinstance(data, dict):
    data = {}

llm = data.setdefault("llm-pi-ai", {})
providers = llm.setdefault("providers", {})
prov = providers.setdefault("freellmapi", {})
prov["displayName"] = "FreeLLMAPI (gratis · nube)"
prov["api"] = "openai-completions"
prov["baseURL"] = base_url
headers = prov.get("headers") if isinstance(prov.get("headers"), dict) else {}
headers["Authorization"] = f"Bearer {api_key}"
prov["headers"] = headers
prov["timeoutMs"] = 600000
prov["streamIdleTimeoutMs"] = 600000

models = []
ids = []
for row in rows:
    row = (row + ["", "", "0", "1"])[:4]
    mid, name, ctx_s, _tools_s = row
    if not mid:
        continue
    try:
        ctx = int(ctx_s)
    except Exception:
        ctx = 0
    if ctx < 4096:
        ctx = 32768
    max_out = max(1024, min(16384, ctx // 8)) if ctx >= 8192 else max(1024, ctx // 2)
    models.append({
        "id": mid,
        "name": name or mid,
        "input": ["text"],
        "contextWindow": ctx,
        "maxTokens": max_out,
    })
    ids.append(mid)

prov["models"] = models

if set_default and ids:
    if target_id not in ids:
        target_id = ids[0]
    # Reemplaza el bloque completo para no arrastrar un reasoningEffort viejo.
    data["agent-default-model"] = {"provider": "freellmapi", "model": target_id}

rendered = yaml.dump(data, Dumper=Yaml12Dumper, sort_keys=False, allow_unicode=True)
if dry_run:
    print(rendered, end="")
else:
    cfg_path.write_text(rendered, encoding="utf-8")
PY
)" || { err "No se pudo sincronizar $DSH_SETTINGS."; return 1; }

    if [ "$dry_run" = "1" ]; then
        printf '%s\n' "$out"
        return 0
    fi

    chmod 600 "$DSH_SETTINGS" 2>/dev/null || true
    local count
    count="$(printf '%s\n' "$tsv" | wc -l | tr -d ' ')"
    if [ "$quiet" = "0" ]; then
        if [ "$set_default" = "1" ]; then
            ok "DSH sincronizado ($DSH_SETTINGS): provider=freellmapi, $count modelos, default=freellmapi/$model"
        else
            ok "DSH sincronizado ($DSH_SETTINGS): provider=freellmapi, $count modelos (default sin cambios)"
        fi
    fi
}

# ── OpenCode ───────────────────────────────────────────────────────────────
freellm_sync_opencode() {
    local set_default=0 dry_run=0 quiet=0 model="$FREELLMAPI_DEFAULT_MODEL" tsv
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --set-default) set_default=1; shift ;;
            --dry-run)     dry_run=1; shift ;;
            --quiet|-q)    quiet=1; shift ;;
            --model)       model="${2:-}"; shift 2 ;;
            --model=*)     model="${1#*=}"; shift ;;
            *) warn "Opción ignorada en freellm sync opencode: $1"; shift ;;
        esac
    done

    freellm_health || return 1
    tsv="$(freellm_models_tsv)" || return 1
    [ -n "$tsv" ] || { err "FreeLLMAPI no devolvió ningún modelo listo."; return 1; }

    if [ "$set_default" = "1" ] && ! printf '%s\n' "$tsv" | cut -f1 | grep -Fxq -- "$model"; then
        warn "El modelo '$model' no está listo en FreeLLMAPI; se usará el primero del catálogo."
        model="$(printf '%s\n' "$tsv" | head -n1 | cut -f1)"
    fi

    if [ "$dry_run" = "0" ]; then
        mkdir -p "$(dirname "$OPENCODE_CONFIG")"
        _freellm_backup "$OPENCODE_CONFIG"
    fi

    local out
    out="$(FREELLM_TSV="$tsv" python3 - "$OPENCODE_CONFIG" "$(freellm_base_url)" "$FREELLMAPI_API_KEY" "$model" "$set_default" "$dry_run" <<'PY'
import json, os, pathlib, sys

cfg_path = pathlib.Path(sys.argv[1])
base_url = sys.argv[2]
api_key = sys.argv[3]
target_id = sys.argv[4]
set_default = sys.argv[5] == "1"
dry_run = sys.argv[6] == "1"
rows = [ln.split("\t") for ln in os.environ.get("FREELLM_TSV", "").splitlines() if ln.strip()]

if cfg_path.exists():
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
else:
    data = {"$schema": "https://opencode.ai/config.json"}

providers = data.setdefault("providers", {})
models = {}
ids = []
for row in rows:
    row = (row + ["", "", "0", "1"])[:4]
    mid, name, ctx_s, tools_s = row
    if not mid:
        continue
    try:
        ctx = int(ctx_s)
    except Exception:
        ctx = 0
    if ctx < 4096:
        ctx = 32768
    max_out = max(1024, min(16384, ctx // 8)) if ctx >= 8192 else max(1024, ctx // 2)
    input_limit = max(1024, ctx - max_out)
    caps = {
        "temperature": True,
        "tools": tools_s == "1",
        "input": ["text"],
        "output": ["text"],
    }
    models[mid] = {
        "name": name or mid,
        "capabilities": caps,
        "limit": {"context": ctx, "input": input_limit, "output": max_out},
    }
    ids.append(mid)

providers["freellmapi"] = {
    "name": "FreeLLMAPI (gratis · nube)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
        "baseURL": base_url,
        "apiKey": api_key,
        "timeout": 600000,
    },
    "models": models,
}

if set_default and ids:
    if target_id not in ids:
        target_id = ids[0]
    data["model"] = f"freellmapi/{target_id}"

rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
if dry_run:
    print(rendered, end="")
else:
    cfg_path.write_text(rendered, encoding="utf-8")
PY
)" || { err "No se pudo sincronizar $OPENCODE_CONFIG."; return 1; }

    if [ "$dry_run" = "1" ]; then
        printf '%s\n' "$out"
        return 0
    fi

    chmod 600 "$OPENCODE_CONFIG" 2>/dev/null || true
    opencode_reload_best_effort
    local count
    count="$(printf '%s\n' "$tsv" | wc -l | tr -d ' ')"
    if [ "$quiet" = "0" ]; then
        if [ "$set_default" = "1" ]; then
            ok "OpenCode sincronizado ($OPENCODE_CONFIG): provider=freellmapi, $count modelos, default=freellmapi/$model"
        else
            ok "OpenCode sincronizado ($OPENCODE_CONFIG): provider=freellmapi, $count modelos (default sin cambios)"
        fi
        echo "Uso directo:"
        echo "  opencode mini -m freellmapi/${model}"
        echo "  opencode run  -m freellmapi/${model} \"explica este repo\""
    fi
}

# ── Sincronización combinada ───────────────────────────────────────────────
freellm_sync() {
    local do_dsh=1 do_oc=1 set_default=0 dry_run=0 quiet=0
    local model="$FREELLMAPI_DEFAULT_MODEL"
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --dsh-only)      do_oc=0; shift ;;
            --opencode-only) do_dsh=0; shift ;;
            --set-default)   set_default=1; shift ;;
            --dry-run)       dry_run=1; shift ;;
            --quiet|-q)      quiet=1; shift ;;
            --model)         model="${2:-}"; shift 2 ;;
            --model=*)       model="${1#*=}"; shift ;;
            *) warn "Opción ignorada en freellm sync: $1"; shift ;;
        esac
    done

    freellm_ensure_running || return 1

    local common=(--model "$model")
    [ "$set_default" = "1" ] && common+=(--set-default)
    [ "$dry_run" = "1" ] && common+=(--dry-run)
    [ "$quiet" = "1" ] && common+=(--quiet)

    if [ "$do_dsh" = "1" ]; then
        freellm_sync_dsh "${common[@]}" || return 1
    fi
    if [ "$do_oc" = "1" ]; then
        freellm_sync_opencode "${common[@]}" || return 1
    fi
}

# ── Estado ─────────────────────────────────────────────────────────────────
freellm_status() {
    echo "FreeLLMAPI:"
    echo "  Base URL:       $(freellm_base_url)"
    local key="${FREELLMAPI_API_KEY:-}"
    if [ -n "$key" ]; then
        echo "  API key:        ${key:0:12}…${key: -4} (en $ENV_FILE)"
    else
        echo "  API key:        (NO definida en $ENV_FILE)"
    fi
    echo "  Modelo defecto: ${FREELLMAPI_DEFAULT_MODEL:-auto}"
    if [ -n "$key" ] && freellm_health >/dev/null 2>&1; then
        local n
        n="$(freellm_models_tsv 2>/dev/null | wc -l | tr -d ' ')"
        echo "  Estado:         OK ($n modelos listos)"
    else
        echo "  Estado:         NO responde (cd ~/develop/freellm && npm run dev)"
    fi

    python3 - "$DSH_SETTINGS" "$OPENCODE_CONFIG" <<'PY'
import json, pathlib, sys

dsh = pathlib.Path(sys.argv[1])
oc = pathlib.Path(sys.argv[2])

try:
    import yaml
except Exception:
    yaml = None

if dsh.exists() and yaml:
    try:
        data = yaml.safe_load(dsh.read_text(encoding="utf-8")) or {}
        prov = (((data.get("llm-pi-ai") or {}).get("providers") or {}).get("freellmapi") or {})
        adm = data.get("agent-default-model") or {}
        if prov:
            print(f"  DeepSeek Harness: configurado ({len(prov.get('models') or [])} modelos, baseURL={prov.get('baseURL')})")
        else:
            print("  DeepSeek Harness: NO configurado (usa: asistenteiacode freellm sync)")
        print(f"    default DSH: {adm.get('provider', '?')}/{adm.get('model', '?')}")
    except Exception as exc:
        print(f"  DeepSeek Harness: error leyendo {dsh}: {exc}")
else:
    print("  DeepSeek Harness: sin settings.yaml")

if oc.exists():
    try:
        data = json.loads(oc.read_text(encoding="utf-8"))
        prov = ((data.get("providers") or {}).get("freellmapi")
                or (data.get("provider") or {}).get("freellmapi") or {})
        if prov:
            models = prov.get("models") or {}
            base = ((prov.get("settings") or prov.get("options") or {}).get("baseURL"))
            print(f"  OpenCode:         configurado ({len(models)} modelos, baseURL={base})")
        else:
            print("  OpenCode:         NO configurado (usa: asistenteiacode freellm sync)")
        model = data.get("model")
        print(f"    default OpenCode: {model}")
    except Exception as exc:
        print(f"  OpenCode: error leyendo {oc}: {exc}")
else:
    print("  OpenCode: sin opencode.json")
PY
}

# ── Prueba rápida ──────────────────────────────────────────────────────────
freellm_test() {
    freellm_ensure_running || return 1
    local base model hdr body code routed
    base="$(freellm_base_url)"
    model="${1:-${FREELLMAPI_DEFAULT_MODEL:-auto}}"
    hdr="$(mktemp)"; body="$(mktemp)"
    log "Probando FreeLLMAPI (modelo: $model)..."
    code="$(curl -sS --max-time 90 -o "$body" -D "$hdr" -w '%{http_code}' \
        "$base/chat/completions" \
        -H "Authorization: Bearer $FREELLMAPI_API_KEY" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Responde solo: OK\"}],\"max_tokens\":16}")" || code="000"
    routed="$(grep -i '^x-routed-via:' "$hdr" 2>/dev/null | tr -d '\r' | head -n1 || true)"
    if [ "$code" = "200" ] && grep -q '"choices"' "$body" 2>/dev/null; then
        ok "FreeLLMAPI OK (HTTP $code)${routed:+ · $routed}"
        python3 - "$body" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    print("  Respuesta:", " ".join(str(content).split())[:160])
    rv = d.get("_routed_via") or {}
    if rv:
        print("  Servido por:", f"{rv.get('platform')}/{rv.get('model')}")
except Exception:
    pass
PY
    else
        err "FreeLLMAPI falló (HTTP $code)."
        head -c 400 "$body" >&2; echo >&2
        rm -f "$hdr" "$body"
        return 1
    fi
    rm -f "$hdr" "$body"
}

# ── Eliminar provider ──────────────────────────────────────────────────────
freellm_remove() {
    if [ -f "$DSH_SETTINGS" ]; then
        _freellm_backup "$DSH_SETTINGS"
        python3 - "$DSH_SETTINGS" <<'PY'
import pathlib, re, sys, yaml


class Yaml12Loader(yaml.SafeLoader):
    pass


Yaml12Loader.yaml_implicit_resolvers = {
    k: [(tag, pat) for tag, pat in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


class Yaml12Dumper(yaml.SafeDumper):
    pass


def _str_representer(dumper, value):
    if value.lower() in ("off", "on", "yes", "no", "y", "n", "true", "false"):
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"')
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


Yaml12Dumper.add_representer(str, _str_representer)

p = pathlib.Path(sys.argv[1])
data = yaml.load(p.read_text(encoding="utf-8"), Loader=Yaml12Loader) or {}
if not isinstance(data, dict):
    data = {}
providers = ((data.get("llm-pi-ai") or {}).get("providers") or {})
removed = False
if isinstance(providers, dict) and "freellmapi" in providers:
    del providers["freellmapi"]
    removed = True
adm = data.get("agent-default-model")
if isinstance(adm, dict) and adm.get("provider") == "freellmapi":
    data["agent-default-model"] = {"provider": "deepseek-official", "model": "deepseek-flash"}
    print("DSH: default devuelto a deepseek-official/deepseek-flash")
p.write_text(yaml.dump(data, Dumper=Yaml12Dumper, sort_keys=False, allow_unicode=True), encoding="utf-8")
print("DSH: provider freellmapi eliminado" if removed else "DSH: freellmapi no estaba configurado")
PY
    fi

    if [ -f "$OPENCODE_CONFIG" ]; then
        _freellm_backup "$OPENCODE_CONFIG"
        python3 - "$OPENCODE_CONFIG" <<'PY'
import json, pathlib, sys

p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text(encoding="utf-8"))
removed = False
for key in ("providers", "provider"):
    box = d.get(key)
    if isinstance(box, dict) and "freellmapi" in box:
        del box["freellmapi"]
        removed = True
model = d.get("model")
if isinstance(model, str) and model.startswith("freellmapi/"):
    del d["model"]
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("OpenCode: provider freellmapi eliminado" if removed else "OpenCode: freellmapi no estaba configurado")
PY
        opencode_reload_best_effort
    fi
    ok "Integración FreeLLMAPI eliminada (backups *.bak-freellm)."
}

# ── Lanzadores ─────────────────────────────────────────────────────────────
freellm_launch_dsh() {
    local model="$FREELLMAPI_DEFAULT_MODEL" extra=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --model)  model="${2:-}"; shift 2 ;;
            --model=*) model="${1#*=}"; shift ;;
            --)       shift; extra+=("$@"); break ;;
            *)        extra+=("$1"); shift ;;
        esac
    done
    freellm_sync --dsh-only --set-default --model "$model" --quiet || return 1
    local dsh_bin="${ASISTENTEIACODE_DSH_BIN:-dsh}"
    if ! command -v "$dsh_bin" >/dev/null 2>&1; then
        err "No se encontró el binario '$dsh_bin' en PATH."
        return 1
    fi
    log "DeepSeek Harness con FreeLLMAPI -> modelo freellmapi/$model"
    exec "$dsh_bin" "${extra[@]}"
}

freellm_launch_opencode() {
    local mode="mini" model="$FREELLMAPI_DEFAULT_MODEL" project_dir="" extra=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            run|mini|tui|desktop) mode="$1"; shift ;;
            --model)    model="${2:-}"; shift 2 ;;
            --model=*)  model="${1#*=}"; shift ;;
            --project)  project_dir="${2:-}"; shift 2 ;;
            --project=*) project_dir="${1#*=}"; shift ;;
            --)         shift; extra+=("$@"); break ;;
            *)          extra+=("$1"); shift ;;
        esac
    done
    [ -n "$project_dir" ] && [ -d "$project_dir" ] && cd "$project_dir" || true

    freellm_sync --opencode-only --quiet || return 1
    local model_spec="freellmapi/$model"

    if [ "$mode" = "desktop" ]; then
        local desk_bin=""
        if ! desk_bin="$(find_opencode_desktop 2>/dev/null)"; then
            _opencode_desktop_missing_msg
            return 1
        fi
        if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -z "${ELECTRON_OZONE_PLATFORM_HINT:-}" ]; then
            export ELECTRON_OZONE_PLATFORM_HINT="auto"
        fi
        local desk_flags=()
        [ "${ASISTENTEIACODE_DESKTOP_GPU:-0}" != "1" ] && desk_flags+=(--disable-gpu)
        log "Lanzando OpenCode Desktop ($desk_bin) -> modelo: $model_spec"
        local desk_log="${TMPDIR:-/tmp}/opencode-desktop.log"
        if ! ( : >>"$desk_log" ) 2>/dev/null; then
            desk_log="${TMPDIR:-/tmp}/opencode-desktop-${USER:-user}.log"
        fi
        nohup "$desk_bin" "${desk_flags[@]}" "${extra[@]}" >"$desk_log" 2>&1 </dev/null &
        ok "OpenCode Desktop iniciado (PID $!). Selecciona: $model_spec"
        return 0
    fi

    if ! command -v opencode >/dev/null 2>&1; then
        err "No se encontró el binario 'opencode' en PATH."
        return 1
    fi
    local oc_flags=()
    [ "${ASISTENTEIACODE_OPENCODE_STANDALONE:-1}" != "0" ] && oc_flags+=(--standalone)
    case "$mode" in
        run)  exec opencode "${oc_flags[@]}" run -m "$model_spec" "${extra[@]}" ;;
        mini) exec opencode "${oc_flags[@]}" mini -m "$model_spec" "${extra[@]}" ;;
        tui)  exec opencode "${oc_flags[@]}" "${extra[@]}" ;;
    esac
}

freellm_usage() {
    cat <<'EOF'
FreeLLMAPI (gateway de proveedores gratuitos, :3001/v1):

  asistenteiacode freellm start             Arranca el gateway (API :3001 + panel :5173)
  asistenteiacode freellm stop              Detiene el gateway
  asistenteiacode freellm restart           Reinicia el gateway
  asistenteiacode freellm logs [-f]         Muestra/sigue el log del gateway
  asistenteiacode freellm status            Ver si está listo y cómo están DSH/OpenCode
  asistenteiacode freellm test [modelo]     Enviar un chat de prueba a FreeLLMAPI
  asistenteiacode freellm sync              Añadir/actualizar provider freellmapi en DSH y OpenCode
  asistenteiacode freellm sync --set-default [--model ID]
                                            Además fija freellmapi/<ID> como modelo por defecto
  asistenteiacode freellm dsh [--model ID] [args dsh...]
                                            Sincroniza DSH y lo lanza con FreeLLMAPI por defecto
  asistenteiacode freellm opencode [mini|run|tui|desktop] [--model ID] [args...]
                                            Sincroniza OpenCode y lo lanza con -m freellmapi/<ID>
  asistenteiacode freellm remove            Quita el provider freellmapi de DSH y OpenCode

Atajos:  freellm-local [start|stop|restart|status|logs]   Lanzador directo del gateway
         dsh-freellm  ==  asistenteiacode freellm dsh
         opencode-freellm [mini|run|tui|desktop] == asistenteiacode freellm opencode ...
         opencode-freellm-desktop                == asistenteiacode freellm opencode desktop

El gateway se arranca solo al hacer sync/test/dsh/opencode si no está corriendo
(desactívalo con ASISTENTEIACODE_FREELLMAPI_AUTOSTART=0).
EOF
}
