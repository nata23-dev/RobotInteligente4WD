# Alineación por giros con zona muerta angular — evidencia de SIMULACIÓN

Generado por `scripts/sim_alineacion_zona_muerta.py` (2026-12-03T13:46:18). Tabla `measured` del 2026-12-03; paso mínimo de giro 10°. 60 ángulos iniciales (−60°…+60°) × 20 semillas por caso. No es evidencia física.

| Caso | enter/exit (ex) | Convergen | Con ≥2 cambios de signo | Máx. cambios | Máx. pulsos | Pulsos medios | Máx. error final (°) |
|---|---|---|---|---|---|---|---|
| zona muerta 4° | 0.1211/0.182 | 1200/1200 | 116 | 5 | 5 | 2.105 | 5.85 |
| zona muerta 4.5° | 0.1363/0.1973 | 1200/1200 | 50 | 5 | 5 | 1.975 | 5.85 |
| zona muerta 5° | 0.1515/0.2127 | 1200/1200 | 15 | 2 | 5 | 1.889 | 5.85 |
| zona muerta 5.5° **(por defecto)** | 0.1668/0.228 | 1200/1200 | 3 | 2 | 4 | 1.827 | 5.85 |
| zona muerta 6° | 0.182/0.2434 | 1200/1200 | 3 | 2 | 4 | 1.769 | 6.0 |
| referencia sin zona muerta angular (error ≤ 0,02 en ex ≈ 0,7°) | 0.02/0.04 | 286/1200 | 407 | 5 | 7 | 2.664 | 1.436 |

## Limitaciones

- PulseTable.predict interpola linealmente entre 50, 100, 200 y 380 ms: la no linealidad medida solo se refleja en esos puntos.
- 200 ms es cota inferior (se pasa un poco) y 350 ms no tiene cifra: no están representados con fidelidad.
- La cámara simulada está en el centro de giro; en el robot real está adelantada.
- HFOV 60° es la geometría ficticia del simulador, no el de la cámara real.
