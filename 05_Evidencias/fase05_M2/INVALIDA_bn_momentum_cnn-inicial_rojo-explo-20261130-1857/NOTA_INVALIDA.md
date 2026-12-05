# Corrida INVÁLIDA (se conserva como evidencia del defecto)

Primera corrida exploratoria real (30/11/2026 18:57). **No usar sus métricas.**

Defecto: BatchNormalization con momento 0,99 (valor por defecto de Keras) y ~11 pasos por
época ⇒ las medias móviles no convergieron; en inferencia la red daba salida casi uniforme
(pérdida de validación ≈ ln 4 = 1,386 constante) y la parada temprana se detuvo en las
épocas 2–19. Resultado: exactitud fuera de pliegue 19–49 %, umbrales degenerados (0,99/0,90).

Corrección: momento 0,9, mínimo 20 épocas antes de parar, paciencia 15, máx. 80 épocas,
tasa de aprendizaje 2e-3 y aumentos fotométricos algo más suaves. Los pesos de esta corrida
se borraron (eran locales, no versionados); solo queda este informe.
