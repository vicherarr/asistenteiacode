---
name: android-cli-workflow
description: "Flujo moderno android CLI-first (v1.1+) para crear, documentar, compilar, renderizar previews, gestionar SDK/emuladores, instalar con delta, ejecutar, analizar y perfilar apps Android en CachyOS."
whenToUse: "Úsala al inicializar proyectos Android, gestionar SDK/AVDs, consultar APIs en Android Knowledge Base, compilar, renderizar previews Compose, desplegar en emulador o analizar APKs y rendimiento."
---

# Flujo Moderno `android` CLI-First (v1.1+ en CachyOS)

**Regla de prioridad:** usa siempre `android` CLI antes que herramientas legacy (`sdkmanager`, `avdmanager`, `adb install`, `adb shell uiautomator dump`, `apkanalyzer`). Usa `./gradlew` únicamente para tests/lint y `adb` únicamente para `devices`, `logcat` filtrado y `am force-stop`.

| Tarea | Comando preferido (`android` CLI) | Solo si no hay subcomando |
| :--- | :--- | :--- |
| Entorno y SDK | `android info`, `android sdk list/install/update` | — |
| Crear / inspeccionar proyecto | `android create`, `android describe` | — |
| Documentación oficial | `android docs search` / `android docs fetch` | — |
| Compilar artefactos | `android build --build-working-dir app -- --console=plain` | `./gradlew assembleDebug` (fallback) |
| Unit / UI Tests / Lint | — | `./gradlew testDebugUnitTest / connectedDebugAndroidTest / lintDebug` |
| Previews sin emulador | `android preview list/render/release` | — |
| Emulador / AVDs | `QT_QPA_PLATFORM=xcb android emulator start/stop/list/create` | — |
| Instalar / Lanzar (delta) | `android install`, `android run` | Nunca `adb install -r` |
| Inspección / Interacción / Captura | `android layout`, `android input`, `android screen` | `adb logcat` / `adb devices` / `am force-stop` |
| Análisis APK y Profiling | `android analyze`, `android profiler`, `android device hub` | — |

## 1. Entorno, SDK, documentación y creación de proyecto
```bash
# Verificar entorno y componentes del SDK
android info
android sdk list --all | head -n 40
# android sdk install platforms/android-36 build-tools/36.0.0

# Consultar APIs oficiales antes de programar (cero alucinaciones)
android docs search "Material 3 adaptive navigation"
# android docs fetch kb://...

# Ver plantillas y crear proyecto Compose + Material 3 + AGP moderno (flag: --min-sdk)
android create --list
android create empty-activity --name="MiApp" --namespace="com.example.miapp" --min-sdk=26 -o ./apps/mi-app

# Inspeccionar estructura y targets del proyecto
android describe
```

## 2. Compilación, previews sin emulador y tests (salida filtrada para 128K)
```bash
# Compilar artefactos con android CLI (en proyectos multimódulo estándar usar --build-working-dir app)
android build --build-working-dir app -- --console=plain | tail -n 60
# En memoria ajustada (MemAvailable < 3.5 GiB):
# android build --build-working-dir app -- --no-daemon --console=plain | tail -n 60

# Ante fallos de compilación, filtra solo el error:
android build --build-working-dir app -- --console=plain 2>&1 | grep -E "ERROR|FAILURE|e: |Execution failed" | head -n 60

# Validar UI Compose sin arrancar emulador (en Kotlin top-level, el FQN real lleva sufijo Kt: ArchivoKt.PreviewFun)
# Ejecuta SIEMPRE list primero y usa --fqn literal devuelto:
android preview list --build-working-dir app
android preview render --build-working-dir app --component-tree --fqn=com.example.miapp.ui.MainKt.MainPreview -o /tmp/previews
# Solo árbol JSON sin imagen (rápido para inspección textual):
android preview render --build-working-dir app --component-tree --no-image --fqn=com.example.miapp.ui.MainKt.MainPreview
# Si usaste --daemon, libera memoria al terminar:
android preview release

# Unit tests rápidos en JVM (Capa 1) y Lint (únicos comandos Gradle directos)
./gradlew testDebugUnitTest --console=plain | tail -n 60
./gradlew lintDebug --console=plain | tail -n 60
```

## 3. Emulador, instalación delta y ejecución
```bash
# Listar AVDs y arrancar emulador con ventana visible en Hyprland/Wayland
android emulator list
QT_QPA_PLATFORM=xcb android emulator start medium_phone
# (Opcional para ahorrar ~740 MiB VRAM: android emulator start --headless medium_phone)
# Espejado de pantalla opcional en ventana desktop: android device hub

# Verificar serial si hay más de un dispositivo
adb devices -l

# Despliegue incremental delta (--use-delta-install activo por defecto)
android install --apks=app/build/outputs/apk/debug/app-debug.apk
android run --apks=app/build/outputs/apk/debug/app-debug.apk
```

## 4. Análisis de artefactos, skills oficiales y perfilado
```bash
# Analizar APK/AAB (tamaño, permisos, optimizaciones)
android analyze --analysis=basic,permissions,optimization --format json app/build/outputs/apk/debug/app-debug.apk | head -n 80

# Perfilado de frames, CPU, Compose composition y heap (Perfetto)
android profiler systemtrace --help
android profiler heapdump --help

# Descubrir o actualizar skills oficiales y la propia CLI
android skills find "compose"
# android update
```
