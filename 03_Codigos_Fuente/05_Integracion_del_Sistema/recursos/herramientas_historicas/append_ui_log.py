from pathlib import Path
p=Path('ESTADO_PROYECTO_ROBOT_INTELIGENTE.md')
old=p.read_bytes()
Path('.tools/bitacora_antes_ui.md').write_bytes(old)
entry='''

## 15. Fase 01.1 — Rediseño integral UX/UI (24/11/2026)

Registro de continuidad v1.6. Base estable 68ebbe0 conservada; trabajo en rama ui/fase-01-1. Alcance exclusivo de presentación; no se inició Fase 02 ni se enviaron órdenes al robot/cámara físicos. Se revisaron bitácora, README, documentación, ui/ y capturas; las cuatro imágenes adjuntas se usaron como referencias conceptuales. referencias_ui/ no estaba presente; no se copiaron cifras, predicciones ni estados de las imágenes.

Se implementó tema claro con la paleta solicitada y variantes de contraste, Segoe UI, iconos lineales propios, paneles reutilizables y navegación lateral. STOP GLOBAL permanece en cabecera; Alt+1..4 cambia de sección y Esc solicita STOP. Se mantiene el cambio de propietario/desarmado/STOP mediante Controller.change_mode, sin modificarlo. Configuración conserva el modo para diagnóstico. Simulación se identifica siempre y sus tiempos no se presentan como Wi-Fi físico.

Automático: cámara original/procesada con aspecto conservado y vacío informativo, cuatro módulos de IA pendientes en cuadrícula, ocho etapas neutrales, registro compacto incremental y acciones deshabilitadas hasta integración. Manual: todos los controles previos, locomoción y ambos servos simultáneos, esquema FL/FR/RL/RR y estado lógico, sin posición o giro medidos. Dataset: manifiesto real por forma/color, progreso, última imagen y meta inicial 150/clase configurable en ui.local.json privado. Los contadores excluyen fixtures, duplicados, faltantes y rutas fuera del destino; no se crearon muestras reales ni artificiales en el dataset. Configuración: siete categorías de formularios tipados sobre el schema y validaciones originales; clave oculta, patrones, tiempos, límites, captura y mantenimiento. Guardar estando armado sigue rechazado.

Archivos modificados: ui/theme.py, ui/main_window.py, ui/components/widgets.py, ui/tabs/{automatico,manual,dataset,configuracion}.py, .gitignore, README y docs/ARQUITECTURA.md. Nuevos: ui/components/icons.py, ui/dataset_view.py, ui/preferences.py, tests/test_ui_redesign.py, tests/ui_redesign_validate.py, docs/DESIGN_SYSTEM.md y docs/VALIDACION_UI_FASE01_1.md. No se modificaron app/, control/, hardware/, ai/, dataset/, firmware/, main.py, requirements ni las pruebas originales. Sin nuevas dependencias de ejecución.

Línea base: 50/50 pruebas aprobadas antes del cambio. Suite final ampliada: 61/61 (50 originales intactas + 11 nuevas). Pruebas nuevas de navegación sin órdenes, formularios/persistencia/máscara, rechazo inválido/armado, intercambio lateral, confirmaciones, STOP/modos, vista procesada pendiente, aspecto de video, datos del manifiesto, meta y contraste. HTTPBridge se bloquea expresamente en las pruebas UI nuevas para impedir hardware real. compileall, pip check, main --smoke-ui, prueba gráfica original y validación ampliada aprobados. Los tiempos exactos están en evidencias/ui_fase01_1/resultados_checks.json y unittest.txt.

35 revisiones sin desbordamientos/recortes: 16 combinaciones de cuatro resoluciones y cuatro secciones, cuatro vistas maximizadas físicas, siete categorías de configuración y ocho vistas tipográficas virtuales a 125/150 %. Se comprobaron tamaños aplicados exactos 1280x720, 1366x768, 1600x900 y 1920x1080; se corrigió el máximo predeterminado de Tk que limitaba la geometría al monitor. Monitor físico 1366x768; captura del área cliente maximizada aproximadamente 1366x697 por área reservada de Windows. Las capturas 1920x1080 intentadas contenían zonas negras fuera del monitor y se descartaron: tamaños mayores y escalados solo se validaron geométricamente, sin afirmar inspección en monitor físico 1080p ni modificar el escalado global de Windows.

Evidencias inspeccionadas: cuatro pantallas actuales y cuatro del commit 68ebbe0, logs de checks y JSON de layouts en evidencias/ui_fase01_1/, excluidos de Git. Se usa captura nativa de la ventana propia para no incluir otras aplicaciones del escritorio. Se corrigieron recortes verticales de IA, meta fuera de panel, flechas pequeñas, scrollbars innecesarias, contraste insuficiente y callbacks after pendientes al cerrar. Registro y telemetría incrementales; salud/video 80 ms y telemetría visual aproximadamente 240 ms. Lectura de manifiesto, thumbnails y preferencias en el trabajador de archivos existente.

Cierre: rediseño validado localmente con simulador. No hay evidencia nueva física ni IA implementada. Firmware y originales sin modificar; configuración privada y preferencias visuales fuera de Git. Commit local de la rama después de checks y auditoría; consultar git log -1. Próximo paso: revisión del operador de la interfaz y puerta física F01–F03 sin movimiento, manteniendo Fase 02 bloqueada hasta autorización.
'''
with p.open('ab') as f:f.write(entry.encode('utf-8'))
assert p.read_bytes().startswith(old)
print('Bitácora ampliada sin alterar el historial anterior')
