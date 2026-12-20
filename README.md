# asistenteiacode

**Un único asistente de IA local para programar.** Este proyecto levanta LLMs que corren en tu
propia máquina (o, opcionalmente, en proveedores gratuitos en la nube) y exponen una **API
OpenAI-compatible** en `http://127.0.0.1:5050/v1`, conectándola a las herramientas que ya usas
para desarrollar: **OpenCode, Continue, Cline, aider, Zed, DeepSeek Harness** o cualquier IDE
compatible.

En una frase: *un "Ollama + lanzador de agentes" afinado para una GPU de 8 GiB*, que arranca el
motor y el modelo adecuados, sincroniza la configuración de las herramientas y te deja el
asistente listo sin tocar archivos a mano.

![Arquitectura de asistenteiacode](docs/arquitectura.svg)

> Diagrama de la arquitectura: tus herramientas hablan con el orquestador por `:5050/v1`, que elige
> el motor local adecuado (o FreeLLMAPI en la nube, opcional).

---

## ¿Qué problema resuelve?

Tener un LLM local útil para programar implica pelear con varias piezas a la vez: elegir motor
(`llama.cpp`, `Strata`, `TabbyAPI/ExLlamaV3`, `LiteRT-LM` o `BigMoeOnEdge`), calibrar cuántas capas
MoE van a CPU, elegir ventana de contexto y caché KV, y luego escribir la URL/modelo correctos en
cada cliente. `asistenteiacode` centraliza todo eso:

- **Un comando** (`asistenteiacode start <preset>`) descarga el modelo si falta, arranca el motor
  con la configuración calibrada, lo expone en `:5050/v1` y, si quieres, sincroniza OpenCode o
  DeepSeek Harness.
- **Presets medidos** para `RTX 4060 Ti 8 GiB + 15 GiB RAM + NVMe`, con contexto agéntico de
  `32K–64K` (y hasta `256K` en los lanzadores de escritorio).
- **Cambio de motor transparente**: el mismo preset puede correr sobre Strata, llama.cpp, TabbyAPI
  o BigMoeOnEdge.
- **Gestor visual de modelos** (`ia-models`): ver, buscar, descargar, borrar, arrancar y **probar
  modelos con métricas en vivo** (TTFT, `tok/s`, fluidez).
- **Lanzadores de agentes** por perfil de trabajo: Android, Game, CAD, modelos sin censura,
  DeepSeek Harness y OpenCode.
- **Modo nube opcional** con FreeLLMAPI para usar cuotas gratuitas de proveedores externos cuando
  tu GPU está ocupada o el modelo local no basta.

---

## Componentes del repositorio

| Pieza | Qué hace |
| --- | --- |
| `bin/asistenteiacode` | CLI principal: `start/stop`, presets, descargas, `bench`, sincronización con IDEs. |
| `lib/model_manager.py` | Núcleo Python sin GUI: catálogo, descargas (con *sharding*), detección de hardware y cliente de pruebas SSE. |
| `lib/model_manager_ui.py` | Interfaz GTK4/Libadwaita del gestor de modelos (`ia-models`). |
| `lib/{common,strata,llama,tabby,litert,bmoe,dsh,opencode,freellm,progress}.sh` | Módulos shell de cada motor, integración y barra de progreso. |
| `bin/dsh-*`, `bin/opencode-*` | Lanzadores "todo en uno" para DeepSeek Harness y OpenCode. |
| `bin/ia-help`, `bin/ia-models` | Chuleta de comandos y acceso directo al gestor visual. |
| `mcp/code_intel_mcp.py` | Servidor MCP local (stdio) para dar contexto de código y memoria de proyecto a los agentes. |
| `scripts/bench_coding.py` | Benchmark de velocidad, *recall* en contexto largo y *tool-calling* agéntico. |
| `scripts/setup_memory_hardening.sh` | Ajustes opcionales de memoria del sistema. |
| `skills/` | Skills reutilizables para flujos Android (CLI, E2E, Material 3). |
| `tests/` | Suite de pytest para CLI, servidor, gestor de modelos y MCP. |
| `docs/arquitectura.svg` | Diagrama de arquitectura que se muestra al inicio de este README. |
| `.env` + `config/coding.env.example` | Configuración local (el `.env` **no** se versiona; contiene rutas y credenciales). |

---

## Motores soportados

- **Strata** (`Niko1221/Strata`): ejecución MoE acelerada con *expert caching* en GPU + RAM + NVMe
  y dibujo especulativo `MTP` / `DFlash2`.
- **llama.cpp** (`llama-server`): binario CUDA 13.5 oficial sin `sudo`, reparto de capas MoE
  (`--n-cpu-moe`), FlashAttention y `mmap` + `--lazy-mode` para tablas PLE.
- **TabbyAPI / ExLlamaV3**: reutiliza el runtime instalado en `~/.asistenteia` (modelos EXL3).
- **LiteRT-LM**: servidor FastAPI OpenAI-compatible puro para modelos `.litertlm`.
- **BigMoeOnEdge** (`bmoe-server`): MoE en CUDA con *streaming* por NVMe.

---

## Instalación rápida

Requisitos: Linux, Python 3 con `pytest` para tests, y `ffmpeg`/herramientas estándar del sistema.
Los motores se instalan en espacio de usuario (**sin `sudo`**).

```bash
ln -sf /home/victor/develop/desarrollo-local/bin/asistenteiacode ~/.local/bin/asistenteiacode

# Instalar llama.cpp (CUDA 13.5 oficial), Strata CLI y BigMoeOnEdge en espacio de usuario
asistenteiacode install-llama
asistenteiacode install-strata
asistenteiacode install-bmoe

# Copiar la plantilla de configuración y ajustar rutas/credenciales locales
cp config/coding.env.example .env
```

*(Opcional para TabbyAPI / EXL3)*:
```bash
asistenteiacode upgrade-exllama
asistenteiacode pull turboderp/Qwen4-35B-A3B-exl3 2.17bpw_h3_ng8
```

---

## Presets calibrados para RTX 4060 Ti (8 GiB) + 15 GiB RAM + NVMe

Todos los presets de programación usan contexto agéntico amplio (`32K`–`64K`) con caché KV de alta
fidelidad (`int8` / `q8_0`, sin degradar a `q4_0` por defecto):

| Preset | Motor | Contexto / KV | Notas |
| --- | --- | --- | --- |
| `strata-qwen4` | `strata` | `65536` / `int8` | Qwen4 35B-A3B Compact + PLE-Q4 (`MTP off`, `vram-reserve=128`, `chunk=512`, `RAM keep 4.0 GiB`, `recovery`) |
| `strata-inkling` | `strata` | `65536` / `fp8` | Inkling-2-Mini SQ-10 + DFlash2 (nativo para 8 GiB VRAM) |
| `llama-qwen3.6` | `llama` | `32768` / `q8_0` | Qwen3.6 35B-A3B IQ3_XXS (`--n-cpu-moe 24`, reutiliza GGUF local) |
| `llama-qwen4` | `llama` | `32768` / `q8_0` | Qwen4 35B-A3B IQ2_XS (`mmap` + `lazy-mode` PLE, para comparar vs Strata) |
| `llama-qwen3.5` | `llama` | `65536` / `q8_0` | Qwen3.5 9B Q4_K_XL (100% GPU a máxima velocidad) |
| `qwen4` / `qwen3.5` | `tabby` | `32768` (`Q8`) | Modelos EXL3 en `~/.asistenteia/exllama/tabbyAPI` |

> Los presets de BigMoeOnEdge (`bmoe-*`) y los modelos sin censura se añaden en los lanzadores de
> escritorio y en `dsh-uncensored` (ver más abajo).

---

## Uso diario

```bash
# Ver presets, GGUFs detectados y estado de instalación
asistenteiacode models

# Arrancar con llama.cpp (reutiliza Qwen3.6 GGUF ya existente) o Strata Qwen4 Compact
asistenteiacode start llama-qwen3.6
asistenteiacode start strata-qwen4

# Descargar cualquier GGUF adicional de Hugging Face
asistenteiacode pull-gguf unsloth/Qwen3.5-9B-GGUF UD-Q4_K_XL
asistenteiacode pull-gguf unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS

# Cambiar esfuerzo de razonamiento (off | low | high | xhigh)
asistenteiacode effort low

# Comparativa de velocidad, recall en contexto largo (~8K), tool-calling agéntico multi-turno y KV hit
asistenteiacode bench llama-qwen3.6 strata-qwen4
asistenteiacode bench qwen4 strata-qwen4 --agentic --effort low

# Estado (endpoint, modelo, versiones de motores, VRAM y RAM), logs y parada
asistenteiacode status
asistenteiacode logs -f
asistenteiacode stop
asistenteiacode stop-all
```

---

## Gestor visual de modelos (`ia-models`)

Abre una aplicación GTK4/Libadwaita para gestionar todo sin línea de comandos:

```bash
ia-models                    # o: asistenteiacode ui
ia-models --check            # comprobar versiones de GTK/Adwaita detectadas
```

Permite:

- Explorar el **catálogo** y los modelos locales detectados (GGUF, EXL3, LiteRT-LM).
- **Descargar** modelos de Hugging Face con barra de progreso, gestión de *shards* y *resume*.
- **Borrar** modelos y ver espacio ocupado.
- **Arrancar/parar** un preset desde la propia interfaz.
- Pestaña **"Probar modelo"**: enviar prompts en *streaming* SSE contra `:5050/v1/chat/completions`,
  separar razonamiento (`reasoning_content` / `<think>`) y ver **TTFT**, **`tok/s`**, tokens,
  tiempo total y un **badge de fluidez**.

---

## Lanzadores DeepSeek Harness (`dsh`, sin visión local por defecto)

Todos los lanzadores arrancan **sin visión local** (reaprovechando VRAM/RAM para más velocidad y
precisión) y **sin emulador automático**. Usa `--vision` para reactivar visión en presets
compatibles o `--emu`/`--headless` para abrir el emulador Android:

```bash
# Android Studio
dsh-android --webapp                        # TabbyAPI Qwen4 64K (~68 tok/s)
dsh-android --128k --webapp                 # TabbyAPI Qwen4 128K (KV 6,4, ~61 tok/s)
dsh-android --256k --webapp                 # TabbyAPI Qwen4 256K (~57 tok/s)
dsh-android --bmoe-qwen4-64k --webapp       # BMOE Qwen4 64K CUDA0 + --overlap
dsh-android --bmoe-qwen4-128k --webapp      # BMOE Qwen4 128K CUDA0 + --overlap
dsh-android --bmoe-qwen4-256k --webapp      # BMOE Qwen4 256K CUDA0
dsh-android --strata --webapp               # Strata Qwen4 Compact 128K
dsh-android --emu --webapp                  # Con emulador gráfico (opcional)
dsh-android --vision --webapp               # Con visión local reactivada (opcional)

# BigMoeOnEdge por perfil de trabajo (android, game o cad)
dsh-bmoe game --qwen4-128k                  # Ventana escritorio Game Studio 128K
dsh-bmoe android --qwen4-128k               # Ventana escritorio Android Studio 128K
dsh-bmoe game --qwen4-64k --web             # En navegador (:3080)
dsh-bmoe game --qwen4-128k --vision         # Con proyector mmproj reactivado
dsh-bmoe cad --qwen4-128k                   # Perfil CAD (FreeCAD + OrcaSlicer)

# Modelos sin censura (dsh-uncensored)
dsh-uncensored                              # Qwen4-35B-A3B Uncensored (DealignAI MoE 128K)
dsh-uncensored --balanced                   # Qwen4-35B-A3B Uncensored Balanced (HauhauCS Q4_K_P 128K)
dsh-uncensored --fast                       # Qwen3.5-9B Uncensored Aggressive (64K, 100% VRAM)
dsh-uncensored --fast --128k                # Qwen3.5-9B Uncensored Aggressive (128K, 100% VRAM)

# Chuleta resumida de todos los comandos (alias: dsh-help)
ia-help
ia-help freellm                             # Solo una sección: uncensored|studios|server|opencode|freellm

# Sincronización y estado en dsh
asistenteiacode start qwen4 --dsh           # Arrancar preset para dsh (solo texto)
asistenteiacode start qwen4 --dsh --vision  # Arrancar preset para dsh con visión
asistenteiacode dsh status                  # Ver modelos e input=[text] en ~/.dsh/settings.yaml
asistenteiacode dsh sync                    # Resincronizar ~/.dsh/settings.yaml (solo texto)
asistenteiacode dsh sync --vision           # Resincronizar habilitando visión en el modelo activo
```

> Chuleta completa (incluyendo todos los comandos de `game-studio`): [`~/.dsh/README.md`](/home/victor/.dsh/README.md).

---

## Conectar OpenCode en un comando

```bash
# Modo rápido diario (~63-68 tok/s): levanta TabbyAPI EXL3 (32K Q8, budget calibrado), sincroniza y abre OpenCode
opencode-tabby
opencode-tabby-desktop
# Equivalentes desde la CLI (admite también --ctx 65536 --cache Q6):
asistenteiacode tabby
asistenteiacode tabby-desktop

# Modo sesión larga 64K: levanta Strata con la mejor configuración medida (64K int8, MTP off,
# vram-reserve=128, chunk=512, ram-keep=4.0 GiB, reasoning_loop_recovery=recover), sincroniza y abre OpenCode
opencode-strata
opencode-strata-desktop
# Equivalentes desde la CLI:
asistenteiacode strata
asistenteiacode strata-desktop

# Ambos admiten reenvío directo de flags a OpenCode (--tui, --effort high, -c, etc.)
opencode-tabby -c
opencode-strata -c

# Sincronizar solo el JSON (con backup) o abrir otro preset directamente
asistenteiacode opencode sync --all
asistenteiacode opencode strata-qwen4
asistenteiacode opencode run llama-qwen3.6 -- "revisa los tests de este repo"
```

---

## FreeLLMAPI — proveedores gratuitos en la nube (`:3001/v1`)

`asistenteiacode` también puede usar **FreeLLMAPI** (https://github.com/tashfeenahmed/freellmapi):
un gateway local OpenAI-compatible que reparte cada petición entre decenas de proveedores con
cuota gratuita (Google AI Studio, Groq, OVH, Kilo, AI Horde…), con *failover* automático. Útil
cuando la GPU está ocupada o quieres un modelo más grande del que cabe en local.

1. Arranca el gateway:
   ```bash
   freellm-local                               # lanzador directo (start|stop|restart|status|logs)
   asistenteiacode freellm start               # equivalente desde asistenteiacode
   # API en http://localhost:3001/v1 · panel en http://localhost:5173
   ```
2. Rellena en `.env` su *unified API key* (y opcionalmente la URL):
   ```env
   FREELLMAPI_DIR=/home/victor/develop/freellm
   FREELLMAPI_URL=http://127.0.0.1:3001/v1
   FREELLMAPI_API_KEY=freellmapi-...
   FREELLMAPI_DEFAULT_MODEL=auto
   ```
3. Sincroniza el catálogo (añade el provider `freellmapi` con los modelos listos a DSH y OpenCode):
   ```bash
   asistenteiacode freellm sync                # añade/actualiza el provider (default sin cambios)
   asistenteiacode freellm sync --set-default  # además lo deja como modelo por defecto
   ```
4. Úsalo:
   ```bash
   asistenteiacode freellm status              # estado del gateway + config DSH/OpenCode
   asistenteiacode freellm test [modelo]       # chat de prueba (muestra X-Routed-Via)
   dsh-freellm                                 # DeepSeek Harness usando FreeLLMAPI
   dsh-freellm --model qwen3.8-27b             # con un modelo concreto del catálogo
   opencode-freellm                            # OpenCode mini con freellmapi/auto
   opencode-freellm run --project ~/mi-app -- "arregla los tests"
   opencode run -m freellmapi/auto "explica este repo"   # directo, sin sincronizar
   asistenteiacode freellm remove              # quitar el provider de DSH y OpenCode
   ```

Los modelos disponibles salen de `GET /v1/models?available=true` del propio FreeLLMAPI, así que
al añadir/quitar claves de proveedor (en el panel de FreeLLMAPI) basta repetir
`asistenteiacode freellm sync` para refrescar DSH y OpenCode. El catálogo incluye además los
pseudo-modelos `auto`, `auto:fast`, `auto:smart`, `auto:reliable`, `auto:balanced` y `fusion`.

> **Seguridad:** la API key **nunca se guarda en el repositorio**. Vive en `.env` (ignorado por
> git) y en los archivos de configuración de DSH/OpenCode, que se escriben con permisos `600` y
> backup `*.bak-freellm` antes de cada sincronización. `config/coding.env.example` solo contiene
> placeholders.
>
> Nota: `dsh-freellm` fija `freellmapi/<modelo>` como modelo por defecto de DSH (igual que
> `dsh sync` hace con el modelo local). Para volver al modelo local: `asistenteiacode dsh sync`.

---

## Contexto de código vía MCP (`code-intel`)

`mcp/code_intel_mcp.py` es un servidor MCP local (stdio JSON-RPC 2.0, sin dependencias externas,
0 MiB VRAM) que da a los agentes "contexto efectivo de 1M+" sobre un repositorio:

- `code_repo_map` — mapa estructural compacto (símbolos y firmas en ~1.5–2K tokens).
- `code_symbol_lookup` — definición exacta de clase/función/Composable/señal.
- `code_symbol_refs` — referencias y llamadas en el repo.
- `code_search_fts` — búsqueda incremental BM25/FTS5 sobre código y docs.
- `project_memory_save` / `project_memory_recall` — memoria episódica persistente por workspace.

Se usa desde DeepSeek Harness y su almacén vive en `~/.local/share/asistenteiacode/code-intel`.

---

## Opciones útiles de `start`

```bash
asistenteiacode start llama-qwen3.6 \
  --engine llama \
  --port 5050 \
  --ctx 32768 \
  --cache q8_0 \
  --effort low \
  --cpu-moe-split 24 \
  --stop-asistente
```

- `--engine strata|bmoe|llama|tabby|litert`: fuerza el motor para cualquier modelo o ruta local `.gguf`/`.strata`.
- `--effort off|low|high|xhigh`: controla el razonamiento (`--thinking off` equivale a `--effort off`).
- `--cpu-moe-split N`: capas/expertos MoE enviados a CPU/RAM (`--n-cpu-moe` en `llama.cpp`, `cpu_moe_split_experts` en TabbyAPI).
- `--mtp auto|on|off`: activa o desactiva *speculative decoding* MTP en Strata (`off` por defecto en 8 GiB VRAM para `strata-qwen4`) o Qwen4 GGUF.
- `--ram-reserve GiB`: RAM reservada al sistema en Strata (`STRATA_RAM_KEEP_GIB`, defecto `4.0`; junto con `STRATA_VRAM_RESERVE=128` y `STRATA_PREFILL_CHUNK=512`).
- `--backend gpu|cpu`: selecciona aceleración en modelos `.litertlm`.
- `--vision` / `--no-vision`: reactiva o desactiva el codificador de visión.
- `--fg`: arranca en primer plano mostrando logs directos en terminal.

Ayuda por comando: añade `help` al final (ej.: `asistenteiacode start help`,
`asistenteiacode freellm sync help`).

---

## Arquitectura aislada

- Config por defecto: `.env` (copia de `config/coding.env.example`).
- Motores gestionados sin `sudo`: `~/.local/share/asistenteiacode/engines/llama.cpp` y `~/.local/bin/strata`.
- Config generada para TabbyAPI: `state/tabby-coding.yml` (pasada con `--config`, sin tocar `~/.asistenteia/exllama/tabbyAPI/config.yml`).
- Benchmark agéntico: `scripts/bench_coding.py` (TTFT, prefill/decode `tok/s`, *recall* a 8K y validación `tool_calls`).
- Servidor OpenAI puro para LiteRT: `server/litert_openai_server.py`.
- Logs y PID propios: `/tmp/asistenteiacode.log` y `/tmp/asistenteiacode.pid`.

---

## Tests

```bash
pytest
# o por archivo
pytest tests/test_cli_and_server.py
pytest tests/test_model_manager.py
pytest tests/test_code_intel_mcp.py
```
