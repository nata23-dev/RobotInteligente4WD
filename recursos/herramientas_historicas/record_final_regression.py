from pathlib import Path
p=Path('ESTADO_PROYECTO_ROBOT_INTELIGENTE.md')
with p.open('ab') as stream:
    stream.write('\nRegresión final previa al commit de consolidación: 65/65, cero fallos/errores/omisiones, 16.797 s. Aplicación, interfaz, comunicación, seguridad, firmware, requisitos e instaladores intactos frente a 46e20f8; única corrección existente en la espera estricta de una prueba. git fsck sin corrupción; blobs sueltos no alcanzables conservados, sin purgar ni publicar.\n'.encode('utf-8'))
