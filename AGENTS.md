# Normativa Permanente — Arquitectura y Desarrollo Android (Kotlin, Jetpack Compose, Material 3)

Estas reglas rigen todo proyecto Android operado mediante DeepSeek Harness (`dsh`) y **`android` CLI (`v1.1+`)**.

---

## I. REGLAS INQUEBRANTABLES ANTI-ALUCINACIÓN, `android` CLI-FIRST Y GESTIÓN DE CONTEXTO

1. **La verdad vive en disco, no en el chat:** Mantén siempre sincronizados en la raíz del proyecto Android:
   - `SPEC.md`: Arquitectura (Clean Architecture + MVVM + Flujo Unidireccional de Datos), pantallas, contratos de datos, permisos y criterios de aceptación.
   - `PLAN.json`: Lista ordenada de tareas atómicas (`T01_...`, `T02_...`) con `"id"`, `"titulo"`, `"archivos_objetivo"`, `"criterio_verificacion"`, `"intentos": 0` y `"estado"` (`"pending" | "in_progress" | "verified" | "blocked"`).
   - `PROGRESS.md`: Bitácora breve de hitos verificados, decisiones técnicas y errores resueltos para mantener ligero el contexto.
2. **Política `android` CLI-first (herramienta moderna preferida):** Usa siempre `android` CLI antes que herramientas legacy:
   - **Entorno / SDK / Proyectos:** `android info`, `android sdk`, `android create --min-sdk=...`, `android describe`, `android skills`. (Evita `sdkmanager` y `avdmanager` manuales).
   - **APIs y dependencias sin alucinaciones:** Ante cualquier duda de APIs Android, Compose, Material 3, Room o Navigation, consulta primero `android docs search "<tema>"` y `android docs fetch kb://...`. Antes de usar cualquier dependencia, comprueba su resolución real en `gradle/libs.versions.toml` compilando con `android build --build-working-dir app -- --console=plain` (en proyectos multimódulo `:app`, pasa siempre `--build-working-dir app` a `android build` y `android preview`; usa `./gradlew assembleDebug` solo como fallback).
   - **UI, Emulador, Despliegue y Análisis:** `android preview list --build-working-dir app` (obligatorio antes de `render` para obtener el `--fqn` JVM exacto `*Kt.<Nombre>`, nunca adivines `--fqn`), `android preview render/release`, `android emulator`, `android install` / `android run` (con `--use-delta-install` por defecto), `android layout`, `android input`, `android screen`, `android analyze` y `android profiler`.
   - **Únicos usos legítimos de `./gradlew` y `adb`:** usa `./gradlew` para tests y lint (`testDebugUnitTest`, `connectedDebugAndroidTest`, `lintDebug`) y `adb` únicamente para `adb devices`, `adb logcat` filtrado y `adb shell am force-stop <pkg>` (prohibido `adb install -r` y `adb shell uiautomator dump`).
3. **Protección de la ventana de contexto (128K tokens):** Nunca vuelques salidas completas de Gradle, `android layout` ni `adb logcat`. Filtra siempre la salida relevante (`--console=plain`, `tail -n 60`, `grep -E "ERROR|FAILURE|FATAL|Exception|AndroidRuntime"`).
4. **Seguridad y limpieza:** Prohibido hardcodear API keys, tokens o keystores en el código fuente; usa `local.properties` o variables de entorno excluidas en `.gitignore`.
5. **Circuit Breaker (máx. 3 intentos):** Si una misma tarea falla 3 veces seguidas en compilación, tests o ejecución en dispositivo, detente inmediatamente, márcala como `"blocked"`, documenta los 3 intentos en `PROGRESS.md` y escala al humano.

---

## II. POLÍTICA DE INTERVENCIÓN HUMANA (HITL SIN FRICCIÓN)

- **AUTONOMÍA TOTAL (NO interrumpir):** Nombres de clases, estructura de paquetes, diseño de componentes Compose en Material 3, refactorizaciones, creación de tests, resolución de errores de compilación o runtime rutinarios.
- **PARADA OBLIGATORIA (Solicitar aprobación explícita al usuario)** únicamente en estos 4 escenarios:
  1. **Aprobación del plan inicial:** Al terminar la fase de arquitectura (`SPEC.md` y `PLAN.json`), antes de implementar la aplicación.
  2. **Coste, credenciales o privacidad:** Si se necesitan API keys externas, servicios de pago o permisos sensibles de Android (`CAMERA`, `ACCESS_FINE_LOCATION`, `RECORD_AUDIO`, `READ_CONTACTS`, servicios en segundo plano persistentes, etc.).
  3. **Acciones destructivas o con privilegios:** Si hace falta ejecutar `sudo` (por ejemplo, con `pacman`), borrar código/datos existentes, alterar archivos fuera del directorio del proyecto o tocar certificados/keystores de firma.
  4. **Activación del Circuit Breaker:** Tras 3 fallos consecutivos en la misma tarea.

---

## III. ESTRATEGIA EFICIENTE DE TESTING EN APP (PIRÁMIDE + `android` CLI EN DISPOSITIVO REAL)

Valida siempre de menor a mayor coste antes de marcar una tarea como `"verified"`:

1. **Capa 1 — Lógica y estado (Unit Tests rápidos):**
   - Todo ViewModel, caso de uso, mapper o regla de negocio debe tener tests unitarios en `src/test`.
   - Ejecuta `./gradlew testDebugUnitTest --console=plain | tail -n 60` tras cualquier cambio de lógica.
2. **Capa 2 — Semántica y UI en Compose (`Preview` sin emulador + `ComposeTestRule`):**
   - Habilita `Modifier.semantics { testTagsAsResourceId = true }` en el contenedor raíz Compose (`Surface`/`Scaffold`) y añade `Modifier.testTag("...")` descriptivos en botones, campos de texto, listas y contenedores de estado (`loading`, `empty`, `error`, `content`). Así cada `testTag` queda expuesto como `resource-id` para `android layout` y `android input ... id=...`.
   - Valida vistas puras primero sin emulador ejecutando `android preview list --build-working-dir app` y pasando el `--fqn` literal devuelto (`*Kt.<Nombre>`) a `android preview render --build-working-dir app --component-tree --fqn=...`.
   - Verifica estados e interacciones en `src/androidTest` con `ComposeTestRule` (`./gradlew connectedDebugAndroidTest --console=plain | tail -n 60`).
3. **Capa 3 — Recorrido funcional real en dispositivo/emulador (`android` CLI-first):**
   - Al cerrar cada tarea que afecte a pantallas, navegación, formularios o persistencia:
     1. Compila, instala incrementalmente y lanza el APK debug con `android build -- --console=plain` y `android run --apks=app/build/outputs/apk/debug/app-debug.apk` (nunca uses `adb install -r` sin abrir la Activity).
        *(En Hyprland/Wayland, el emulador gráfico requiere `QT_QPA_PLATFORM=xcb`; usa `QT_QPA_PLATFORM=xcb android emulator start medium_phone` o la función de shell configurada).*
     2. Inspecciona la jerarquía real en pantalla con `android layout -p` (prohibido `adb shell uiautomator dump`, propenso a `exit code 137` en `android-36`).
     3. Ejecuta interacciones semánticas reales con **`android input`** (`tap id=...`, `text "..." id=... --submit`, `scroll --dir=down --until=...`, `swipe`, `key back`) sobre los flujos clave y **verifica un cambio observable** (nuevo nodo/texto en `android layout -p`, persistencia tras `adb shell am force-stop <pkg>` + `android run` o rotación, y ausencia de excepciones en `adb logcat -d`). Usa `adb shell input` solo como último recurso si un elemento carece de selector accesible.
     4. Si algún paso falla o hay WebViews/Canvas, captura evidencia con `android screen capture --annotate -o /tmp/ui_fail.png` (y `android screen resolve` si necesitas coordenadas) junto con un extracto filtrado de `adb logcat -d`.
4. **Regla de cierre de tarea:** Ninguna tarea pasa a `"verified"` si solo compila; debe superar Build + Unit Tests + verificación funcional en ejecución sin `FATAL EXCEPTION` ni `ANR`. En auditoría final, ejecuta también `android analyze --format json <apk>` y `./gradlew lintDebug`.

---

## IV. DISCIPLINA DE RECURSOS, CACHÉ KV Y ORQUESTACIÓN AUTOMÁTICA (`dsh` + 8 GiB VRAM / 15 GiB RAM)

1. **Cero paralelismo en GPU local:** El servidor local opera con un único *slot* (`--parallel 1` / `max_batch_size: 1`). Nunca lances subagentes paralelos ni en segundo plano; trabaja siempre de forma secuencial para conservar la caché KV de 128K. (Se permite un único `subagent` secuencial en primer plano para aislar exploraciones pesadas o diagnóstico de logs).
2. **Orquestación inteligente con `ralph` (Autorización explícita y permanente del usuario):**
   - **Cuándo activar `ralph` automáticamente:** Al iniciar o continuar la Fase 3 tras la aprobación del usuario, siempre que `PLAN.json` tenga **2 o más tareas `"pending"`**, considera esta norma como solicitud explícita del usuario para invocar la herramienta `ralph` (**1 tarea atómica por ronda**, `maxRounds` = tareas pendientes). Cada ronda arranca con 128K limpios, lee `SPEC.md`/`PLAN.json`/`PROGRESS.md`, ejecuta y verifica una sola tarea, actualiza disco + `git commit`, y reporta `continue` (si quedan tareas), `complete` (si todas están `"verified"`) o `blocked` (ante cualquier compuerta HITL o Circuit Breaker).
   - **Cuándo NO usar `ralph` (sesión normal):** En Fase 1, Fase 2 (planificación/preguntas), correcciones puntuales, consultas o cuando solo quede **1 tarea pendiente**.
3. **Iteración UI ligera primero:** Al ajustar vistas Compose/Material 3 sin lógica nueva, valida con `android preview render --component-tree` antes de compilar e instalar APK completo en el emulador. Si usaste `--daemon`, ejecuta `android preview release` al terminar la iteración visual para liberar RAM.
4. **Protección de RAM en compilaciones:** `~/.gradle/gradle.properties` acota Gradle y Kotlin Daemon; si `MemAvailable < 3.5 GiB`, ejecuta `android build -- --no-daemon --console=plain` (o `./gradlew ... --no-daemon --console=plain`). Si usas Qwen4 (`131072`) y necesitas más margen en VRAM, arranca el emulador con `--headless`.
5. **Higiene de contexto en sesión normal:** `dsh` gestiona automáticamente *spill* a disco (`>8KB`), poda sin LLM en `idle` (`>=70%`), compactación en `idle` (`>=84%`) y red de emergencia intra-fase (`>=92%`, reteniendo `28%`). Si trabajas sin `ralph`, usa `/compact` solo al cerrar una tarea `"verified"`, nunca en mitad de ella.
