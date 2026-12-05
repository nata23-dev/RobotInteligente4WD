# Diagnóstico M9 — Nombres de giro, consumidores y tabla de `atras`

Fecha: 2026-12-03
Rama: `feat/fase-11-giro-atras` (base: `origin/feat/fase-09-integracion` @ `0232573`)

## 1. Estado de `app/config.py::PATTERNS` (antes vs. estado actual)

Orden de ruedas: `[FL, FR, RL, RR]`. Los valores `-1 / 0 / +1` son estados de dirección (sin PWM de velocidad).
Las mediciones físicas de `adelante` (2026-12-02) y `atras` (2026-12-03) fijan las polaridades de avance:
- `adelante = [-1, +1, -1, +1]` ⇒ izquierdas (`FL`, `RL`) avanzan con `-1`; derechas (`FR`, `RR`) avanzan con `+1`.
- `atras    = [+1, -1, +1, -1]` ⇒ izquierdas retroceden con `+1`; derechas retroceden con `-1`.

| Patrón | Antes de M7a (pre-`a14ed9e`) | Actual en `feat/fase-09-integracion` y `feat/fase-11-giro-atras` | Sentido cinemático (visto desde arriba) | Estado |
|---|---|---|---|---|
| `adelante` | `[-1, 1, -1, 1]` | `[-1, 1, -1, 1]` | Avance | Medido físicamente (02/12/2026) |
| `atras` | `[1, -1, 1, -1]` | `[1, -1, 1, -1]` | Retroceso | Medido físicamente (03/12/2026); deriva pendiente |
| `girar_izquierda` | `[-1, -1, -1, -1]` (invertido: horario) | `[1, 1, 1, 1]` | Izquierdas atrás, derechas adelante ⇒ **antihorario (izquierda)** | Corregido en código (`a14ed9e`); **pendiente verificación física posterior** |
| `girar_derecha` | `[1, 1, 1, 1]` (invertido: antihorario) | `[-1, -1, -1, -1]` | Izquierdas adelante, derechas atrás ⇒ **horario (derecha)** | Corregido en código (`a14ed9e`); **pendiente verificación física posterior** |
| `izquierda` | `[1, 1, -1, -1]` | `[1, 1, -1, -1]` | Lateral izquierdo (asume rodillos en X) | **Sin verificar sentido físicamente** (no modificado) |
| `derecha` | `[-1, -1, 1, 1]` | `[-1, -1, 1, 1]` | Lateral derecho (asume rodillos en X) | **Sin verificar sentido físicamente** (no modificado) |

### Hallazgo crítico del diagnóstico

Commits previos ya integrados en `origin/feat/fase-09-integracion` (`a14ed9e` y `3c886ec`, 2026-12-02, M7a) **ya intercambiaron** `girar_izquierda` y `girar_derecha` en `app/config.py::PATTERNS`, `config.example.json`, `calibration/config.compartida.json`, agregaron migración automática en memoria en `app/config.py::load()` para `config.local.json` antiguo (`[-1,-1,-1,-1]` / `[1,1,1,1]`) y reasignaron las 28 filas de giro en `calibration/mediciones_pulsos_2026-12-02.csv` y `calibration/pulse_table.json`.

**Decisión técnica:** **NO** se volvió a intercambiar `PATTERNS`, pues hacerlo revertiría `a14ed9e`, contradiría la cinemática respecto a `adelante` y `atras` y reintroduciría el defecto original.

## 2. Auditoría de consumidores por capa (verificación de ausencia de inversión compensada)

| Capa | Archivo y líneas | Cómo define el sentido | ¿Compensa inversión antigua? |
|---|---|---|---|
| Definición única de patrones | `app/config.py:22-34`, `166-192` | `girar_izquierda=[1,1,1,1]`, `girar_derecha=[-1,-1,-1,-1]`; migra par antiguo en memoria con advertencia | No |
| Configuraciones públicas | `config.example.json:40-51`, `calibration/config.compartida.json:40-51` | Mismos vectores que `PATTERNS` | No |
| Interfaz manual | `ui/tabs/manual.py:80-87`, `292-294` | `↶ Giro izquierdo` → `girar_izquierda`; `↷ Giro derecho` → `girar_derecha`; resuelve en `config["patterns"]` | No |
| Interfaz configuración | `ui/tabs/configuracion.py:156-200`, `431-438` | Edita `draft["patterns"]`; botón intercambiar solo afecta `izquierda`/`derecha` (laterales) | No |
| Percepción | `ai/percept.py:97-99` | `ex = (cx - x_target·W)/(W/2)`: `ex < 0` izquierda, `ex > 0` derecha | No |
| Lógica difusa | `ai/fuzzy_rules.py:77-80`, `136-164` | `SIGN_TO_PATTERN`: `izq` (`ex < 0`) → `girar_izquierda`; `der` (`ex > 0`) → `girar_derecha` | No |
| Heurística | `ai/heuristics.py:122-137`, `823-827`, `902-915` | Emite `MotionCaps` por nombre de patrón; `BUSCAR` no hace barrido ciego en v1 | No |
| Runner / Puerto | `control/autonomy.py:180-185`, `296-304` | Resuelve `s.patterns[pattern]` a `(fl, fr, rl, rr)` sin inversión | No |
| Simulador 2D | `simulation/world.py:176-179` | `girar_izquierda` → `turn = +mean` (antihorario, `+θ`); `girar_derecha` → `turn = -mean` (horario, `-θ`) | No |
| Cámara simulada | `simulation/camera.py:125`, `177` | `u = W/2 - f·left/forward`; `left > 0` ⇒ `ex < 0`; `+θ` reduce `left` y acerca `ex` a `0` | No |
| Simulación en vivo | `app/live_simulation.py:132`, `243-248` | Mapa inverso dinámico `{tuple(v): k for k, v in patterns.items()}` | No |
| Tabla de pulsos | `calibration/mediciones_pulsos_2026-12-02.csv:38-65`, `calibration/pulse_table.json:104-179` | 28 filas de giro reasignadas con trazabilidad `medido_con_rotulo_antiguo=...`; 350 ms sin cifra omitido (sin inventar) | No |

## 3. Actualización de `atras` en `calibration/pulse_table.json`

- Fuente: mediciones físicas de la operadora (2026-12-03), añadidas a `calibration/mediciones_pulsos_2026-12-02.csv` con `medido_fisicamente;fecha=2026-12-03;fuente=operadora`.
- Esquema: `schema_version=2`, `source="measured"`, `date="2026-12-03"` (`app/pulse_table.py` sin cambios).
- Rango medido: `50–350 ms`, `min_effective_ms = 50`, `drift_mean = null`, `drift_std = null`.
- Resumen por duración:
  - `50 ms`: `n=3`, media `1.266667 cm`, std `0.251661 cm`, mín `1.0 cm`, máx `1.5 cm`
  - `100 ms`: `n=4`, media `4.825000 cm`, std `0.464579 cm`, mín `4.2 cm`, máx `5.3 cm`
  - `200 ms`: `n=3`, media `12.466667 cm`, std `0.152753 cm`, mín `12.3 cm`, máx `12.6 cm`
  - `350 ms`: `n=3`, media `22.400000 cm`, std `0.000000 cm`, mín `22.4 cm`, máx `22.4 cm` (3 valores idénticos)
- Política de interpolación: lineal monótona dentro de `50–350 ms`, `None` fuera de rango (sin extrapolación).
