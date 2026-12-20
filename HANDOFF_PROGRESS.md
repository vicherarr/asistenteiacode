# Documento de Progreso y Traspaso (Handoff) — `desarrollo-local` / `ia-models`

Fecha: `2026-12-19`  
Repositorio: `/home/victor/develop/desarrollo-local`  
Plan de referencia: `/root/.gemini/antigravity-cli/brain/dc6d5bcc-8d7e-49ab-8622-15498574d468/implementation_plan.md`

---

## 1. Objetivo general y entorno

Completar la herramienta visual nativa **GTK4 + Libadwaita** (`ia-models` / `asistenteiacode ui`) en `/home/victor/develop/desarrollo-local` con tres mejoras aprobadas:

1. **Garantía de un único modelo local cargado cada vez:** al arrancar un modelo, detener de forma incondicional cualquier instancia o motor local previo y esperar a que se liberen puerto y VRAM antes de iniciar el nuevo, serializando arranques concurrentes.
2. **Integración fluida con DeepSeek Harness y OpenCode:** poder descargar o elegir un modelo, cargarlo en `:5050` y abrirlo ya listo y seleccionado por defecto en **DeepSeek Harness** (perfil `web`, `android-studio`, `game-studio` o `cad-studio`, sin sobrescribir el modelo recién cargado) o en **OpenCode** (`Terminal Mini` u `opencode-desktop` con carpeta de proyecto opcional).
3. **Pestaña/ventana sencilla de testing (`Probar modelo`):** enviar prompts en *streaming* SSE contra `:5050/v1/chat/completions`, separar opcionalmente razonamiento (`reasoning_content` / `<think>`) y mostrar métricas de fluidez en vivo (**TTFT**, **`tok/s`**, **tokens**, **tiempo total** y badge de fluidez).

### Entorno del equipo
- **SO / Escritorio:** Linux (Omarchy / Hyprland / Wayland `wayland-1`), usuario propietario `victor:victor`.
- **Hardware:** NVIDIA GeForce RTX 4060 Ti (`8188 MiB` VRAM), `~15 GiB` RAM (`15816 MiB`), NVMe.
- **Stack GUI:** `/usr/bin/python3` con `Gtk 4.24.2` y `Adw 1.10.0`.
- **Tests:** `pytest` no está en `/usr/bin/python3`; usar `/home/victor/develop/cadStudio/.venv/bin/pytest`.
- **Nota sobre servidor activo:** durante el desarrollo puede haber un `bmoe-server` real escuchando en `127.0.0.1:5050` (y `dsh` en `127.0.0.1:3080`). No matarlo en pruebas aisladas.

---

## 2. Estado de Git en este momento

Salida observada de `git status -s` en `/home/victor/develop/desarrollo-local`:

- Modificados:
  - `bin/asistenteiacode`
  - `bin/dsh-android`
  - `bin/dsh-uncensored` *(de fase anterior: barra de progreso Zenity)*
  - `bin/ia-help` *(documenta `ia-models` / `asistenteiacode ui`)*
  - `lib/common.sh`
  - `lib/opencode.sh`
- Nuevos (untracked):
  - `bin/ia-models` *(enlazado desde `~/.local/bin/ia-models`; también existe `~/.local/share/applications/ia-models.desktop`)*
  - `lib/model_manager.py`
  - `lib/model_manager_ui.py`
  - `lib/progress.sh` *(de fase anterior: progreso gráfico Zenity)*
  - `tests/test_model_manager.py`

---

## 3. Trabajo YA implementado en disco (Pasos 1, 2 y 3 completos)

### Base ya funcional de la fase anterior
- `bin/ia-models`, `~/.local/bin/ia-models`, `~/.local/share/applications/ia-models.desktop`
- `lib/model_manager.py` + `lib/model_manager_ui.py`: inventario unificado de modelos locales y externos (`bmoe`, `llama`, `tabby`, `strata`, `litert`), borrado seguro (shards, `mmproj`, cachés, enlaces), catálogo de presets + BigMoeOnEdge remoto, explorador de Hugging Face Hub y descargas `.part` resumibles con SHA-256.
- `lib/progress.sh` integrado en `dsh-android`, `dsh-uncensored`, `cad-studio`, `game-studio` y `deepseek-harness`.
- `tests/test_model_manager.py`: 7 tests base ya creados y pasados antes de esta fase.

### Paso 1 — Modelo único en shell CLI (`DONE`)
- **`lib/common.sh`**:
  - Reforzado `stop_server()` para detener `$PID_FILE`, `strata` (si `ACTIVE_BACKEND=strata` o hay procesos `strata-q4-lite|strata-inkling|strata.*serve`), `tabby-coding.yml`, `litert_openai_server.py`, `llama-server` y `bmoe-server` del puerto activo.
  - Añadido `ensure_single_local_model_slot()` (línea `667`):
    1. Llama siempre a `stop_server()`.
    2. Limpia motores LLM residuales (`llama-server`, `bmoe-server`, `litert_openai_server.py`, `tabby-coding.yml`, `strata`, `ollama ps`), respetando `ASISTENTEIACODE_SKIP_GLOBAL_ENGINE_CLEANUP=1` para tests aislados.
    3. Detiene AsistenteIA si ocupa GPU y `stop_asist=1` o `ASISTENTEIACODE_AUTO_STOP_ASISTENTE=1`.
    4. Espera hasta 4 s (`16 × 0.25 s`) a que el puerto objetivo quede libre.
- **`bin/asistenteiacode`**:
  - Añadido flag `--opencode-default` (líneas `72`, `187`, `376`) que ejecuta `opencode_sync --all --set-default --quiet`.
  - Bloqueo atómico por directorio en `$STATE_DIR/start.lock.d` (líneas `286–308`) con detección de PID muerto y liberación antes de `exec` cuando `fg=1`.
  - Llamada incondicional a `ensure_single_local_model_slot "$host" "$port" "$stop_asist"` (línea `312`).

### Paso 2 — Integración CLI en DeepSeek Harness y OpenCode (`DONE`)
- **`bin/dsh-android`**:
  - Añadidos flags `--no-llm` / `--external-llm` (`skip_llm=1`, líneas `76`, `109`, `148`, `160`) para abrir `android-studio` usando el modelo ya activo en `:5050` sin sobrescribirlo (misma convención que ya tienen `cad-studio` y `game-studio`).
- **`lib/opencode.sh`**:
  - Incluidos modelos `bmoe` en `_collect_opencode_models_json` (`llama|bmoe`).
  - Añadido `--set-default` en `opencode_sync` (línea `86`), escribiendo `"model": "asistenteiacode/<activo>"` en `~/.config/opencode/opencode.json` + `opencode reload`.
  - Añadido `--project DIR` / `--project=DIR` en `opencode_launch`.

### Paso 3 — Núcleo Python con streaming y clientes (`DONE`)
- **`lib/model_manager.py`**:
  - Actualizados `build_start_command(..., stop_asistente=False, opencode_default=False)` y `start_model_sync(..., stop_asistente=True, opencode_default=True)` (línea `1779`).
  - Añadido `launch_dsh_profile(cfg, profile="web", project_dir=None, restart_if_different_profile=True)` (línea `1857`): sincroniza `~/.dsh/settings.yaml`, reinicia `:3080` solo si estaba corriendo otro perfil distinto y abre `deepseek-harness`, `dsh-android --no-emu --no-llm --webapp`, `game-studio --external-llm --webapp` o `cad-studio --external-llm --webapp`.
  - Añadido `launch_opencode_client(cfg, mode="mini", project_dir=None)` (línea `1928`): ejecuta `opencode sync --all --set-default --quiet` y abre `opencode-desktop` o terminal (`alacritty`/`kitty`/`foot`) con `opencode mini -m asistenteiacode/<modelo_id>`.
  - `launch_external_client` delega en `launch_dsh_profile` / `launch_opencode_client`.
  - Añadidos `classify_fluency(decode_tps)` (línea `1988`) y `stream_chat_completion(...)` (línea `1997`): cliente SSE contra `http://{host}:{port}/v1/chat/completions` con `cancel_event`, separación de `reasoning_content` / `<think>...</think>`, `usage.completion_tokens` (o recuento de chunks), `ttft_s`, `total_s`, `decode_tps`, `fluency_label` y `fluency_level`.

---

## 4. Qué FALTA por implementar (Pasos 4 y 5)

### Paso 4 — `lib/model_manager_ui.py` (GTK4 4.24 + Libadwaita 1.10)

Todavía **no** se ha editado `lib/model_manager_ui.py` en esta fase. Falta implementar:

1. **Barra de estado superior mejorada en `ModelManagerWindow`**:
   - Añadir botones rápidos junto a `Detener :5050`:
     - **`Probar`**: cambia a la pestaña `"test"`.
     - **`Abrir DSH`**: menú/selector de perfil (*Web*, *Android Studio*, *Game Studio*, *CAD Studio*) llamando a `mm.launch_dsh_profile`.
     - **`Abrir OpenCode`**: menú *Terminal Mini* / *OpenCode Desktop* llamando a `mm.launch_opencode_client`.
2. **`UseModelDialog` mejorado**:
   - Mostrar aviso explícito si ya hay otro modelo corriendo en `:5050` (*"Detendrá automáticamente «modelo_actual» antes de cargar este"*).
   - Añadir selectores de integración:
     - Perfil de DeepSeek Harness (`web`, `android-studio`, `game-studio`, `cad-studio`).
     - Modo de OpenCode (`mini` / `desktop`) + selector opcional de carpeta de proyecto (`Gtk.FileDialog`).
   - Ofrecer 4 acciones claras tras cargar el modelo:
     - **Solo servidor `:5050`**
     - **Cargar + Probar prompt aquí** (cambia a la pestaña `"test"`)
     - **Cargar + DeepSeek Harness** (`mm.launch_dsh_profile`)
     - **Cargar + OpenCode** (`mm.launch_opencode_client`)
   - Evitar arranques concurrentes desde la UI usando un flag/lock `_starting_model` en `ModelManagerWindow`.
3. **Nueva 4.ª pestaña `Probar modelo` (`name="test"`) en `self.view_stack`**:
   - Cabecera con el modelo activo en `:5050` (actualizada desde `_apply_local_data`, con botón para ir a la pestaña `"local"` si el servidor está detenido).
   - Chips de prompts rápidos (`Presentación`, `Python Quicksort`, `Razonamiento lógico`).
   - Controles compactos: `Temperatura`, `Max tokens`, `System prompt` desplegable (`Adw.ExpanderRow`), switch `Mostrar pensamiento`.
   - `Gtk.TextView` multilínea para el prompt (`Ctrl+Enter` envía mediante `Gtk.EventControllerKey`), botones **`Enviar`**, **`Detener`** (`cancel_event.set()`) y **`Limpiar`**.
   - Streaming en hilo secundario llamando a `mm.stream_chat_completion(...)` y actualizando GTK únicamente con `GLib.idle_add`:
     - Bloque de razonamiento opcional (`reasoning_content` / `<think>`).
     - `Gtk.TextView` de respuesta.
     - Barra de métricas en vivo: **`TTFT`**, **`tok/s`**, **`tokens`**, **`tiempo total`** y badge de fluidez con `mm.classify_fluency`.

### Paso 5 — Pruebas y verificación

1. Ampliar `tests/test_model_manager.py` con tests para:
   - `stream_chat_completion` contra un `HTTPServer` mock SSE (`reasoning_content` + `<think>` + `content` + `usage` + cancelación con `threading.Event` + `TTFT`/`tok/s`/`classify_fluency`).
   - `ensure_single_local_model_slot` y `start.lock.d` en entorno aislado (con `ASISTENTEIACODE_SKIP_GLOBAL_ENGINE_CLEANUP=1` para NO detener el `bmoe-server` real del usuario en `:5050`).
   - `opencode_sync --all --set-default --dry-run` verificando `"model": "asistenteiacode/..."` e inclusión de `bmoe`.
   - `dsh-android --no-llm --webapp --dry-run` verificando `skip_llm=1 needs_start=0`.
2. Asegurar propiedad `victor:victor` en todos los archivos modificados/creados bajo `/home/victor/`.
3. Ejecutar exactamente estos checks tras finalizar:
   ```bash
   bash -n bin/asistenteiacode bin/dsh-android bin/ia-models lib/common.sh lib/opencode.sh
   python3 -m py_compile lib/model_manager.py lib/model_manager_ui.py tests/test_model_manager.py
   su -s /bin/bash victor -c 'cd /home/victor/develop/desarrollo-local && /home/victor/develop/cadStudio/.venv/bin/pytest -v tests/test_model_manager.py'
   su -s /bin/bash victor -c 'ia-models --check && asistenteiacode ui --check'
   ```
4. Ejecutar prueba gráfica real GTK4/Libadwaita en Wayland (`WAYLAND_DISPLAY=wayland-1`, `XDG_RUNTIME_DIR=/run/user/1000`, `DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus`) verificando que cargan las 4 pestañas (`local`, `catalog`, `explore`, `test`) y `UseModelDialog` sin errores.
5. *(Opcional)* Actualizar el walkthrough con los resultados reales verificados.

---

## 5. Detalles y trampas conocidas (Pitfalls)

- **`Adw.ActionRow` interpreta Pango markup** en `title` y `subtitle`: escapar siempre textos dinámicos con `GLib.markup_escape_text(...)`.
- **Hilos GTK:** nunca manipular widgets desde hilos secundarios; usar siempre `GLib.idle_add(...)` asegurándose de que el callback devuelva `False` o `None`.
- **Proteger el servidor real en `:5050` durante tests:** usar siempre `ASISTENTEIACODE_SKIP_GLOBAL_ENGINE_CLEANUP=1` al probar `stop_server` o `ensure_single_local_model_slot`.
- **`pytest`:** no está instalado en `/usr/bin/python3`; usar `/home/victor/develop/cadStudio/.venv/bin/pytest`.
- **`pending_tag` en `stream_chat_completion`:** si `pending_tag` se vacía al final del stream, conviene enviarlo también vía `on_chunk` o renderizar `final_stats["content"]` / `final_stats["reasoning"]` al finalizar en la UI para no perder el último fragmento.
- **Permisos:** mantener `chown victor:victor` en todos los archivos creados/editados dentro de `/home/victor/`.
- **`dsh-android` con `skip_llm=1`:** comprobar que no reinicia `:5050` y conserva el modelo activo al llamar `asistenteiacode dsh sync`.
- **Tests previos `tests/test_cli_and_server.py`:** en este equipo `cadStudio/.venv` (Python 3.14) no tiene `fastapi` y `~/.asistenteia/venv` (Python 3.11) no tiene `pytest`, así que las pruebas de la nueva funcionalidad van en `tests/test_model_manager.py`.
