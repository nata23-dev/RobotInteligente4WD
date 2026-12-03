"""Referencias físicas de solo lectura; ángulos ordenados no son posiciones medidas."""
from collections.abc import Mapping
import datetime
import json
import math
from pathlib import Path
from types import MappingProxyType

PATH = Path(__file__).resolve().parents[1] / "calibration/medidas_fisicas.json"
from app.contracts import SHAPES


def _keys(data, keys, field):
    if not isinstance(data, Mapping) or set(data) != set(keys):
        raise ValueError(f"medidas_fisicas.{field}: claves exactas {sorted(keys)}")


def _angle(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"medidas_fisicas.{field}: entero entre {low} y {high}")


def load(path=PATH):
    """No crea, migra ni escribe archivos. Devuelve mapeos inmutables."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"medidas_fisicas: archivo ausente o ilegible ({Path(path).name})") from exc
    except ValueError as exc:
        raise ValueError("medidas_fisicas: JSON inválido") from exc
    _keys(data, ("schema_version", "source", "date", "evidence", "grip_contact_deg", "base", "reach_cm"), "raiz")
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError("medidas_fisicas.schema_version: se requiere 1")
    if data['source'] != 'measured':
        raise ValueError("medidas_fisicas.source: se requiere measured")
    if data['evidence'] != 'medido_por_operador_angulos_ordenados':
        raise ValueError("medidas_fisicas.evidence: se requiere medido_por_operador_angulos_ordenados")
    try:
        if not isinstance(data['date'], str):
            raise ValueError()
        datetime.date.fromisoformat(data['date'])
    except ValueError:
        raise ValueError("medidas_fisicas.date: fecha ISO requerida") from None
    _keys(data['grip_contact_deg'], SHAPES, 'grip_contact_deg')
    for shape, value in data['grip_contact_deg'].items():
        _angle(value, 35, 60, f'grip_contact_deg.{shape}')
    _keys(data['base'], ('center_deg', 'right_limit_deg', 'left_limit_deg', 'increasing_angle_direction'), 'base')
    base = data['base']
    for key in ('center_deg', 'right_limit_deg', 'left_limit_deg'):
        _angle(base[key], 35, 90, f'base.{key}')
    if not base['right_limit_deg'] <= base['center_deg'] <= base['left_limit_deg']:
        raise ValueError('medidas_fisicas.base: límites deben contener el centro')
    if base['center_deg'] != 75:
        raise ValueError('medidas_fisicas.base.center_deg: HOME del firmware requiere 75')
    if base['increasing_angle_direction'] != 'izquierda':
        raise ValueError('medidas_fisicas.base.increasing_angle_direction: izquierda')
    _keys(data['reach_cm'], ('from_front_wheels', 'from_camera'), 'reach_cm')
    for key, value in data['reach_cm'].items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'medidas_fisicas.reach_cm.{key}: número finito positivo')
    return MappingProxyType({k: MappingProxyType(v) if isinstance(v, dict) else v
                             for k, v in data.items()})
