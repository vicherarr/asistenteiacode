---
name: android-material3-design
description: "Guía de diseño UI/UX móvil Android en Jetpack Compose y Material 3: sistema visual, Dynamic Color, tipografía, navegación adaptativa, accesibilidad, testTagsAsResourceId y validación con android preview."
whenToUse: "Úsala al diseñar pantallas, flujos de navegación, temas Material 3, componentes Compose, previews o tokens visuales en apps Android."
---

# Diseño UI/UX Móvil Android (Jetpack Compose + Material 3)

## 1. Sistema de diseño y tokens Material 3
- Ante dudas sobre componentes o APIs recientes de Compose/Material 3, consulta primero la documentación oficial con `android docs search "Material 3 <componente>"` y `android docs fetch kb://...`.
- Centraliza colores, tipografía y formas en `ui/theme/` (`Color.kt`, `Type.kt`, `Theme.kt`, `Shape.kt`).
- Soporta tema claro y oscuro de forma nativa y ofrece **Dynamic Color** en Android 12+ (`Build.VERSION.SDK_INT >= Build.VERSION_CODES.S`) con una paleta de marca coherente como respaldo.
- Evita colores o tamaños literales dispersos (`Color(0xFF...)`, `14.sp` sueltos); usa `MaterialTheme.colorScheme.*` y `MaterialTheme.typography.*` (ej. `headlineSmall`, `titleMedium`, `bodyLarge`, `labelMedium`).
- Aplica `enableEdgeToEdge()` en `ComponentActivity` y respeta `WindowInsets` (`Scaffold` `innerPadding`, `imePadding()`, `navigationBarsPadding()`).

## 2. Arquitectura visual, semántica y flujo unidireccional (UDF)
- Cada pantalla expone un `UiState` inmutable (`sealed interface` o `data class`) con representación explícita de los 4 estados: **`Loading`**, **`Empty`**, **`Error`** (con acción de reintento) y **`Success`**.
- Separa el contenedor con `ViewModel` (`*Route`) del composable puro sin estado (`*Screen(state, onAction)`), permitiendo `@Preview` deterministas sin dependencias de runtime.
- Habilita `Modifier.semantics { testTagsAsResourceId = true }` en el contenedor raíz (`Surface`/`Scaffold`) y asigna `Modifier.testTag("pantalla_elemento_rol")` estable a botones, inputs, listas y contenedores de estado para habilitar interacción directa con `android layout` y `android input ... id=<testTag>`.

## 3. Ergonomía móvil, accesibilidad y diseño adaptable
- **Objetivos táctiles:** mínimo `48.dp x 48.dp` en botones, iconos clicables y filas de acción.
- **Accesibilidad:** `contentDescription` significativo en iconos informativos (`null` solo en decorativos), `semantics(mergeDescendants = true)` en tarjetas compuestas y contraste mínimo WCAG AA sobre `surface` / `primaryContainer`.
- **Adaptabilidad:** evalúa `WindowWidthSizeClass` (`Compact`, `Medium`, `Expanded`) para pasar de `NavigationBar` inferior en móvil vertical a `NavigationRail` en ancho extendido/plegables sin duplicar lógica.
- **Retroalimentación visual:** estados presionados/deshabilitados claros, `SnackbarHost` para confirmaciones no bloqueantes, diálogos modales solo ante acciones destructivas y soporte de teclado IME (`KeyboardOptions`, `ImeAction.Done/Search/Next`).

## 4. Validación visual y estructural previa sin emulador (`android preview`)
- Añade `@Preview(showBackground = true)` y `@Preview(uiMode = Configuration.UI_MODE_NIGHT_YES)` en pantallas y componentes clave.
- Inspecciona la estructura JSON (`--component-tree`) y/o renderiza PNGs sin arrancar el emulador ni consumir VRAM (ejecuta siempre `list` primero; en Kotlin los `@Preview` top-level llevan sufijo `Kt`, p.ej. `TaskPreviewKt.TaskListPreview`):
  ```bash
  android preview list --build-working-dir app
  android preview render --build-working-dir app --component-tree --fqn=<FQN_DE_PREVIEW_LIST> -o /tmp/previews
  # Solo árbol de componentes JSON (rápido para validar bounds/semántica):
  android preview render --build-working-dir app --component-tree --no-image --fqn=<FQN_DE_PREVIEW_LIST>
  # Si usaste --daemon, libera memoria al cerrar la iteración UI:
  android preview release
  ```
