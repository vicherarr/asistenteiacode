# asistenteiacode

CLI independiente y ligera para levantar **LLMs locales solo para programar** en una API OpenAI-compatible unificada (`http://127.0.0.1:5050/v1`), conectando **OpenCode**, **Continue**, **Cline**, **aider**, **Zed** o cualquier IDE.

Reutiliza los runtimes **TabbyAPI / ExLlamaV3** y **LiteRT-LM** ya instalados en `~/.asistenteia` sin cargar el asistente de voz, ni su prompt, ni Whisper/Kokoro, ni tocar la configuración de AsistenteIA.

---

## Instalación rápida

```bash
ln -sf /home/victor/develop/desarrollo-local/bin/asistenteiacode ~/.local/bin/asistenteiacode
```

Para preparar `Qwen4-35B-A3B-exl3` (`2.17bpw_h3_ng8` en 8 GiB VRAM + 16 GiB RAM + NVMe):

```bash
asistenteiacode upgrade-exllama
asistenteiacode pull turboderp/Qwen4-35B-A3B-exl3 2.17bpw_h3_ng8
```

---

## Uso diario

```bash
# Ver presets curados y modelos locales detectados
asistenteiacode models

# Arrancar Qwen4 (híbrido GPU+CPU+SSD) o un modelo 100% GPU como Qwen3.5 / LiteRT Gemma
asistenteiacode start qwen4
asistenteiacode start qwen3.5
asistenteiacode start gemma-e4b

# Cambiar esfuerzo de razonamiento (off | low | high | xhigh) en caliente
asistenteiacode effort
asistenteiacode effort off
asistenteiacode effort high

# Estado (endpoint, modelo, VRAM y RAM), logs y parada
asistenteiacode status
asistenteiacode logs -f
asistenteiacode stop            # para solo asistenteiacode
asistenteiacode stop-all        # para todo (asistenteiacode + AsistenteIA + Ollama)
```

### Conectar OpenCode en un comando

```bash
# Registra/actualiza providers.asistenteiacode en ~/.config/opencode/opencode.json (con backup)
asistenteiacode opencode sync --all

# O arranca el modelo y abre OpenCode directamente sobre él
asistenteiacode opencode mini qwen4
asistenteiacode opencode run qwen4 -- "revisa los tests de este repo"
```

*(Una vez dado de alta `asistenteiacode` en `opencode.json`, cualquier `asistenteiacode start <modelo>` actualiza automáticamente OpenCode).*

---

## Opciones útiles de `start`

```bash
asistenteiacode start qwen4 \
  --port 5050 \
  --ctx 8192 \
  --cache Q4 \
  --effort low \
  --cpu-moe-split 176 \
  --stop-asistente
```

- `--effort off|low|high|xhigh`: controla el razonamiento (`--thinking off` equivale a `--effort off`).
- `--cpu-moe-split N`: número de expertos MoE por capa enviados a CPU/RAM (útil para afinar el equilibrio VRAM/RAM de Qwen4 en 8 GiB + 16 GiB).
- `--backend gpu|cpu`: selecciona aceleración en modelos `.litertlm` (`gemma-e4b`, `gemma-12b`).
- `--fg`: arranca en primer plano mostrando logs directos en terminal.

---

## Arquitectura aislada

- Config por defecto: `.env` (copia de `config/coding.env.example`).
- Config generada para TabbyAPI: `state/tabby-coding.yml` (pasada con `--config`, sin tocar `~/.asistenteia/exllama/tabbyAPI/config.yml`).
- Servidor OpenAI puro para LiteRT: `server/litert_openai_server.py` (FastAPI sobre `litert_lm.Engine` con `automatic_tool_calling=False` para devolver `tool_calls` al IDE).
- Logs y PID propios: `/tmp/asistenteiacode.log` y `/tmp/asistenteiacode.pid`.
