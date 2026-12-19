---
name: android-e2e-testing
description: "Protocolo de testing Android en 3 capas con android CLI-first: Unit Tests en src/test, Preview + ComposeTestRule con testTagsAsResourceId, y recorrido real con android run/layout/input/screen + adb logcat."
whenToUse: "Úsala antes de marcar cualquier tarea Android como verified o al depurar fallos de UI, navegación, estado o runtime en dispositivo/emulador."
---

# Protocolo de Testing Android por Capas (`android` CLI-First)

Ninguna tarea se cierra solo porque compile: debe superar **Build + Unit Tests + verificación funcional en ejecución** sin `FATAL EXCEPTION` ni `ANR`.

## Capa 1 — Lógica y estado (`src/test`)
- Cubre todo `ViewModel`, `UseCase`, `Repository` fake/in-memory y `Mapper`.
- Ejecuta tras cada cambio de lógica:
  ```bash
  ./gradlew testDebugUnitTest --console=plain | tail -n 60
  ```

## Capa 2 — Semántica y UI en Compose (`Preview` sin emulador + `ComposeTestRule`)
- **Contrato obligatorio de selectores:** añade `Modifier.semantics { testTagsAsResourceId = true }` en el contenedor raíz (`Surface`/`Scaffold`) y `Modifier.testTag("pantalla_elemento_rol")` en botones, inputs, listas y contenedores de estado (`loading`, `empty`, `error`, `content`). Así `android layout` y `android input ... id=<testTag>` interactúan de forma 100% determinista sin depender de coordenadas ni idioma.
- Valida primero vistas puras sin emulador (obteniendo siempre el `--fqn` literal vía `list`):
  ```bash
  android preview list --build-working-dir app
  android preview render --build-working-dir app --component-tree --no-image --fqn=<FQN_DE_PREVIEW_LIST>
  ```
- Verifica los 4 estados e interacciones en `src/androidTest` con `createComposeRule()` / `createAndroidComposeRule<MainActivity>()`:
  ```bash
  ./gradlew connectedDebugAndroidTest --console=plain | tail -n 60
  ```

## Capa 3 — Recorrido funcional real en emulador/dispositivo (`android` CLI)
1. **Compilación, despliegue delta y lanzamiento completo:**
   ```bash
   android build --build-working-dir app -- --console=plain | tail -n 40
   android run --apks=app/build/outputs/apk/debug/app-debug.apk
   ```
2. **Inspección de jerarquía UI real (prohibido `adb shell uiautomator dump`, propenso a `exit code 137` en `android-36`):**
   ```bash
   android layout -p | head -n 120
   # Alternativas útiles: android layout --flat -p | head -n 120  /  android layout --full -p
   ```
   - Si `android layout -p` no muestra tu app, verifica `adb devices`, relanza con `android run --apks=app/build/outputs/apk/debug/app-debug.apk` y captura pantalla con `android screen capture --annotate -o /tmp/ui_check.png`.
3. **Interacción semántica real con `android input` (selectores `id=`, `text=`, `desc=`, `clz=`, `clickable=true`, `scrollable=true`):**
   ```bash
   # Pulsar un botón por testTag/resource-id esperando a que aparezca
   android input tap id=fab_add_task --wait=5000

   # Escribir texto con espacios de forma nativa y enviar (reemplaza texto existente)
   android input text "Comprar pan" id=input_task_title --submit

   # Hacer scroll hasta que aparezca un elemento objetivo
   android input scroll --dir=down --until=text="Comprar pan" scrollable=true

   # Deslizar y teclas de navegación (back, home, enter, recents)
   android input swipe --dir=left id=task_card_1
   android input key back
   ```
   - *(Solo como último recurso si un elemento carece de selector accesible o está en un WebView/Canvas: usa `android screen capture --annotate -o /tmp/screen.png` + `android screen resolve --screenshot /tmp/screen.png --string "#3"`).*
   - Tras cada flujo clave, vuelve a inspeccionar con `android layout -p` para confirmar el cambio observable y valida persistencia tras reinicio frío (`adb shell am force-stop <pkg>` + `android run --apks=app/build/outputs/apk/debug/app-debug.apk`).
4. **Logs filtrados (único uso habitual de `adb` — nunca sin filtrar):**
   ```bash
   # Limpiar antes del escenario:
   adb logcat -c
   # Revisar errores tras el recorrido:
   adb logcat -d | grep -E "ERROR|FAILURE|FATAL|Exception|AndroidRuntime|ANR" | tail -n 60
   ```
5. **Evidencia visual y feedback humano (NO usar `read_image` en local):**
   ```bash
   android screen capture --annotate -o /tmp/ui_fail.png
   # La visión local está desactivada por defecto: NO llames a `read_image` con modelos locales.
   # Si `android layout -p` no explica un problema visual (WebView, Canvas, solapes o estética),
   # comparte la ruta `/tmp/ui_fail.png` con el usuario vía `ask_user_question` para pedir feedback humano.
   # Si necesitas coordenadas exactas de cajas #N anotadas por texto:
   # android screen resolve --screenshot /tmp/ui_fail.png --string "#3"
   ```
