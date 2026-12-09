#!/usr/bin/env bash
# Integración y sincronización automática de DeepSeek Harness (~/.dsh/settings.yaml).

_dsh_served_model_id() {
    local be="$1" mref="$2" served="${3:-}"
    if [ -n "$served" ] && [ "$served" != "$mref" ]; then
        echo "$served"
        return 0
    fi
    if [ "$be" = "strata" ]; then
        _strata_default_served_id "$mref"
        return 0
    fi
    echo "$mref"
}

dsh_sync() {
    local dry_run=0 quiet=0 model_ovr="" ctx_ovr=""
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --dry-run)  dry_run=1; shift ;;
            --quiet)    quiet=1; shift ;;
            --model)    model_ovr="${2:-}"; shift 2 ;;
            --model=*)  model_ovr="${1#*=}"; shift ;;
            --ctx)      ctx_ovr="${2:-}"; shift 2 ;;
            --ctx=*)    ctx_ovr="${1#*=}"; shift ;;
            *) warn "Opción ignorada en dsh sync: $1"; shift ;;
        esac
    done

    load_active_state
    local host="${ACTIVE_HOST:-$HOST}" port="${ACTIVE_PORT:-$PORT}"
    local be="${ACTIVE_BACKEND:-}" mref="${ACTIVE_MODEL:-}" ctx="${ACTIVE_CTX:-0}" served="${ACTIVE_SERVED_MODEL:-}"

    if [ -z "$mref" ]; then
        local spec
        if spec="$(resolve_model_spec "$DEFAULT_MODEL" 2>/dev/null)"; then
            IFS='|' read -r be mref ctx _ _ _ _ _ _ _ _ _ _ <<<"$spec"
        else
            be="strata"
            mref="qwen4-35b-a3b:Compact"
            ctx="131072"
        fi
    fi

    [ -n "$ctx_ovr" ] && ctx="$ctx_ovr"
    [ "${ctx:-0}" -gt 0 ] || ctx=131072

    local target_id
    if [ -n "$model_ovr" ]; then
        target_id="$model_ovr"
    else
        target_id="$(_dsh_served_model_id "$be" "$mref" "$served")"
    fi

    if [ "$dry_run" = "0" ]; then
        mkdir -p "$(dirname "$DSH_SETTINGS")"
        if [ -f "$DSH_SETTINGS" ]; then
            [ -f "${DSH_SETTINGS}.bak-asistenteiacode.orig" ] || cp "$DSH_SETTINGS" "${DSH_SETTINGS}.bak-asistenteiacode.orig"
            cp "$DSH_SETTINGS" "${DSH_SETTINGS}.bak-asistenteiacode"
        fi
    fi

    local out
    if ! out="$(python3 - "$DSH_SETTINGS" "$host" "$port" "$target_id" "$ctx" "$dry_run" <<'PY'
import pathlib, re, sys, yaml

cfg_path = pathlib.Path(sys.argv[1])
host = sys.argv[2]
port = sys.argv[3]
target_id = sys.argv[4]
ctx = int(sys.argv[5]) if sys.argv[5].isdigit() and int(sys.argv[5]) > 0 else 131072
dry_run = sys.argv[6] == "1"


class Yaml12Loader(yaml.SafeLoader):
    pass


# Evita que PyYAML (YAML 1.1) convierta 'off'/'on'/'yes'/'no' en booleanos.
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


def _fix_efforts(entry):
    eff = entry.get("reasoningEfforts")
    if not isinstance(eff, dict):
        return
    fixed = {}
    for k, v in eff.items():
        nk = "off" if k is False else ("on" if k is True else str(k))
        nv = "off" if v is False else ("on" if v is True else str(v))
        fixed[nk] = nv
    entry["reasoningEfforts"] = fixed


if cfg_path.exists():
    data = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=Yaml12Loader) or {}
else:
    data = {}

if not isinstance(data, dict):
    data = {}

data["agent-default-model"] = {
    "provider": "asistenteiacode",
    "model": target_id,
}

llm = data.setdefault("llm-pi-ai", {})
providers = llm.setdefault("providers", {})
prov = providers.setdefault("asistenteiacode", {})
prov.setdefault("displayName", "AsistenteIA Code (local)")
prov.setdefault("api", "openai-completions")
prov["baseURL"] = f"http://{host}:{port}/v1"
headers = prov.setdefault("headers", {})
headers.setdefault("Authorization", "Bearer asistenteiacode-local")
prov.setdefault("timeoutMs", 600000)
prov.setdefault("streamIdleTimeoutMs", 600000)

models = prov.setdefault("models", [])
max_out = max(4096, min(16384, ctx // 8)) if ctx >= 8192 else max(1024, ctx // 2)

found = False
for entry in models:
    if isinstance(entry, dict):
        _fix_efforts(entry)
        if entry.get("id") == target_id:
            entry["contextWindow"] = ctx
            entry["maxTokens"] = max_out
            found = True

if not found:
    models.append({
        "id": target_id,
        "name": f"{target_id} (local {ctx // 1024}K)",
        "contextWindow": ctx,
        "maxTokens": max_out,
        "reasoningEfforts": {
            "off": "off",
            "low": "low",
            "high": "high",
            "xhigh": "xhigh",
        },
    })

rendered = yaml.dump(data, Dumper=Yaml12Dumper, sort_keys=False, allow_unicode=True)
if dry_run:
    print(rendered, end="")
else:
    cfg_path.write_text(rendered, encoding="utf-8")
PY
    )"; then
        err "No se pudo sincronizar $DSH_SETTINGS."
        return 1
    fi

    if [ "$dry_run" = "1" ]; then
        printf '%s\n' "$out"
    elif [ "$quiet" = "0" ]; then
        ok "dsh sincronizado ($DSH_SETTINGS): default=asistenteiacode/${target_id}, contextWindow=${ctx}"
    fi
}

dsh_status() {
    if [ ! -f "$DSH_SETTINGS" ]; then
        echo "dsh settings: no encontrado ($DSH_SETTINGS)"
        return 1
    fi
    python3 - "$DSH_SETTINGS" <<'PY'
import pathlib, sys, yaml

data = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")) or {}
adm = data.get("agent-default-model") or {}
prov = ((data.get("llm-pi-ai") or {}).get("providers") or {}).get("asistenteiacode") or {}
print("Settings:      ", sys.argv[1])
print("Modelo defecto:", f"{adm.get('provider', '?')}/{adm.get('model', '?')}")
print("Base URL:      ", prov.get("baseURL", "n/d"))
for m in prov.get("models") or []:
    if isinstance(m, dict):
        print(f"  • {m.get('id')} (contextWindow={m.get('contextWindow')}, maxTokens={m.get('maxTokens')})")
PY
}
