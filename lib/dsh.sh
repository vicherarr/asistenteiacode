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
    local dry_run=0 quiet=0 model_ovr="" ctx_ovr="" vision_ovr=""
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --dry-run)    dry_run=1; shift ;;
            --quiet)      quiet=1; shift ;;
            --vision)     vision_ovr="yes"; shift ;;
            --no-vision)  vision_ovr="no"; shift ;;
            --model)      model_ovr="${2:-}"; shift 2 ;;
            --model=*)    model_ovr="${1#*=}"; shift ;;
            --ctx)        ctx_ovr="${2:-}"; shift 2 ;;
            --ctx=*)      ctx_ovr="${1#*=}"; shift ;;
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
            be="tabby"
            mref="Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8"
            ctx="65536"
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

    # Por defecto, dsh desactiva visión en modelos locales (solo texto -> feedback humano en lugar de VLM local).
    # Los presets siguen preparados con soporte de visión: activa con `--vision` o `ASISTENTEIACODE_DSH_VISION=1`.
    local allow_vision="0"
    if [ "$vision_ovr" = "yes" ]; then
        allow_vision="1"
    elif [ "$vision_ovr" = "no" ]; then
        allow_vision="0"
    elif declare -F vision_flag_enabled >/dev/null 2>&1 && vision_flag_enabled "${ASISTENTEIACODE_DSH_VISION:-${DSH_LOCAL_VISION:-off}}"; then
        allow_vision="1"
    fi

    local vision_enabled="0"
    if [ "$allow_vision" = "1" ] && [ "${ACTIVE_VISION:-}" != "no" ]; then
        if [ "$be" = "strata" ] && [ "${STRATA_VISION_MODE:-cpu}" != "off" ] && [[ "${target_id,,}" == *qwen4* ]]; then
            vision_enabled="1"
        elif [ "$be" = "tabby" ]; then
            local t_spec="" t_vis=""
            t_spec="$(resolve_model_spec "${ACTIVE_PRESET:-$mref}" tabby 2>/dev/null || true)"
            IFS='|' read -r _ _ _ _ t_vis _ <<<"$t_spec"
            if [ -f "$STATE_DIR/tabby-coding.yml" ] && grep -qE "^[[:space:]]*model_name:[[:space:]]*${mref}$" "$STATE_DIR/tabby-coding.yml" 2>/dev/null; then
                if grep -qE "^[[:space:]]*vision:[[:space:]]*false$" "$STATE_DIR/tabby-coding.yml" 2>/dev/null; then
                    vision_enabled="0"
                elif grep -qE "^[[:space:]]*vision:[[:space:]]*true$" "$STATE_DIR/tabby-coding.yml" 2>/dev/null; then
                    vision_enabled="1"
                fi
            elif [ "$t_vis" = "yes" ] || [ -f "$TABBY_DIR/models/${mref}/preprocessor_config.json" ]; then
                vision_enabled="1"
            fi
        elif [ "$be" = "bmoe" ]; then
            local b_spec="" b_vis=""
            b_spec="$(resolve_model_spec "${ACTIVE_PRESET:-$mref}" bmoe 2>/dev/null || true)"
            IFS='|' read -r _ _ _ _ b_vis _ <<<"$b_spec"
            if [ "${ASISTENTEIACODE_BMOE_VISION:-$b_vis}" = "no" ] || [ "${ASISTENTEIACODE_BMOE_VISION:-$b_vis}" = "off" ]; then
                vision_enabled="0"
            elif declare -F bmoe_has_vision_served >/dev/null 2>&1 && bmoe_has_vision_served "$host" "$port"; then
                vision_enabled="1"
            elif declare -F bmoe_find_mmproj >/dev/null 2>&1; then
                local gp_vis=""
                gp_vis="$(resolve_gguf_path "$mref" 2>/dev/null || true)"
                [ -n "$gp_vis" ] && bmoe_find_mmproj "$gp_vis" >/dev/null 2>&1 && vision_enabled="1"
            fi
        fi
    fi

    local out
    if ! out="$(python3 - "$DSH_SETTINGS" "$host" "$port" "$target_id" "$ctx" "$dry_run" "$vision_enabled" <<'PY'
import pathlib, re, sys, yaml

cfg_path = pathlib.Path(sys.argv[1])
host = sys.argv[2]
port = sys.argv[3]
target_id = sys.argv[4]
ctx = int(sys.argv[5]) if sys.argv[5].isdigit() and int(sys.argv[5]) > 0 else 131072
dry_run = sys.argv[6] == "1"
vision_enabled = sys.argv[7] == "1"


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
if "minicpm5" in target_id.lower():
    max_out = min(max_out, 6144)

desired_input = ["text", "image"] if vision_enabled else ["text"]

# Catálogo limpio de modelos curados (TabbyAPI Qwen4 + BMOE Qwen4 Q4_K_M + respaldo Qwen3.6)
# para evitar acumular modelos obsoletos o apagados en el desplegable de dsh.
# Todos los modelos locales se declaran solo texto por defecto (sin visión); solo el modelo activo
# expone ["text", "image"] si se solicitó visión explícitamente (--vision / ASISTENTEIACODE_DSH_VISION=1).
curated_models = [
    {
        "id": "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8",
        "name": "Qwen4 35B-A3B · TabbyAPI 64K (Defecto rápido ~60 t/s, solo texto)",
        "input": ["text"],
        "contextWindow": 65536,
        "maxTokens": 8192,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "high"},
    },
    {
        "id": "Qwen4-35B-A3B-Q4_K_M.gguf",
        "name": "Qwen4 35B-A3B · BMOE 128K Q4_K_M (CUDA+NVMe, solo texto)",
        "input": ["text"],
        "contextWindow": 131072,
        "maxTokens": 16384,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"},
    },
    {
        "id": "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "name": "Qwen4 35B-A3B Uncensored · BMOE 128K Q4_K_M (DealignAI, solo texto)",
        "input": ["text"],
        "contextWindow": 131072,
        "maxTokens": 16384,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"},
    },
    {
        "id": "Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf",
        "name": "Qwen4 35B-A3B Uncensored Balanced · BMOE 128K Q4_K_P (HauhauCS, solo texto)",
        "input": ["text"],
        "contextWindow": 131072,
        "maxTokens": 16384,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"},
    },
    {
        "id": "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        "name": "Qwen3.5 9B Uncensored Aggressive · BMOE 64K 100% VRAM (Rápido, solo texto)",
        "input": ["text"],
        "contextWindow": 65536,
        "maxTokens": 8192,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"},
    },
    {
        "id": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
        "name": "Qwen3.6 35B-A3B · BMOE 128K (Respaldo RAM ligero, solo texto)",
        "input": ["text"],
        "contextWindow": 131072,
        "maxTokens": 16384,
        "reasoningEfforts": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"},
    },
]

clean_models = []
found = False
for cm in curated_models:
    entry = dict(cm)
    if entry["id"] == target_id:
        entry["contextWindow"] = ctx
        entry["maxTokens"] = max_out
        entry["input"] = list(desired_input)
        vis_tag = " + Visión" if vision_enabled else " (solo texto)"
        if target_id == "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8":
            entry["name"] = f"Qwen4 35B-A3B · TabbyAPI {ctx // 1024}K NVMe KV{vis_tag}"
        elif target_id == "Qwen4-35B-A3B-Q4_K_M.gguf":
            entry["name"] = f"Qwen4 35B-A3B · BMOE {ctx // 1024}K Q4_K_M{vis_tag}"
        elif target_id == "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf":
            entry["name"] = f"Qwen4 35B-A3B Uncensored · BMOE {ctx // 1024}K Q4_K_M{vis_tag}"
        elif target_id == "Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf":
            entry["name"] = f"Qwen4 35B-A3B Uncensored Balanced · BMOE {ctx // 1024}K Q4_K_P{vis_tag}"
        elif target_id == "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf":
            entry["name"] = f"Qwen3.5 9B Uncensored Aggressive · BMOE {ctx // 1024}K 100% VRAM{vis_tag}"
        elif target_id == "Qwen3.6-35B-A3B-Q4_K_M.gguf":
            entry["name"] = f"Qwen3.6 35B-A3B · BMOE {ctx // 1024}K{vis_tag}"
        found = True
    clean_models.append(entry)

if not found:
    clean_models.insert(0, {
        "id": target_id,
        "name": f"{target_id} (local {ctx // 1024}K)",
        "input": list(desired_input),
        "contextWindow": ctx,
        "maxTokens": max_out,
        "reasoningEfforts": {
            "off": "off",
            "low": "low",
            "high": "high",
            "xhigh": "xhigh",
        },
    })

prov["models"] = clean_models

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
        ok "dsh sincronizado ($DSH_SETTINGS): default=asistenteiacode/${target_id}, contextWindow=${ctx}, vision=$([ "$vision_enabled" = "1" ] && echo on || echo off)"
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
        inp = ",".join(m.get("input") or ["text"])
        print(f"  • {m.get('id')} (contextWindow={m.get('contextWindow')}, maxTokens={m.get('maxTokens')}, input=[{inp}])")
PY
}
