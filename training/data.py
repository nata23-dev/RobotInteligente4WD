"""Muestras de entrenamiento desde el dataset REAL, en modo estrictamente de solo lectura.

Fuente de verdad de las etiquetas: ``dataset.labels.resolve(root)`` (etiqueta
efectiva con las correcciones de M0b). Nunca la carpeta. Este módulo **no**
llama a ``consistent()``, ``recover()``, ``set_review`` ni ``split_sessions``
(todas escriben) y no abre ningún archivo del dataset en modo escritura.

Recorte = el de la aplicación en vivo (prueba de no-skew en
``tests/test_cnn_training_data.py``):

1. Se reconstruye la imagen normalizada con ``ai.perception.Perception`` y la
   configuración de visión guardada con cada original (``vision_v2.jsonl →
   transform``) sobre los valores por defecto actuales.
2. La caja sale del detector HSV de la aplicación: el único candidato del color
   etiquetado (igual que la derivación de ``dataset/capture.py``) o, si hay
   varios, el dominante (área ≥ ``DOMINANCE`` × la segunda).
3. **Solo para el rojo**, si el detector por defecto no encuentra la figura (las
   sesiones 03–05 tienen luz azulada y el rojo aparece con tono ≈ 150–165, fuera
   del intervalo por defecto 170–179/0–10), se usa una máscara de rojo
   ampliada (``WIDE_RED``) con la misma morfología. Se registra en
   ``box_source`` y el informe desglosa las métricas por origen de la caja.
4. ``crop_from_box(normalized, box, margin)`` con ``margin = crop_margin`` de la
   configuración guardada (0,12 en todo el dataset actual), la MISMA función
   que usa ``ai.cnn_provider`` en vivo con el margen de ``metadata.json``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import copy
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from ai.preprocess import PreprocessSpec, classifier_input, crop_from_box
from app.contracts import CLASS_LABELS, SHAPES

DOMINANCE = 3.0
# Rojo ampliado SOLO para localizar la caja al construir el dataset de entrenamiento
# (no cambia la visión de la aplicación). Tono 0–12 y 140–179, S ≥ 50, V ≥ 50.
WIDE_RED = ([0, 50, 50, 12, 255, 255], [140, 50, 50, 179, 255, 255])
MAX_NEGATIVE_CROPS = 2
PROFILES = {
    # perfil → (colores positivos admitidos, colores admitidos para no_objetivo)
    "inicial_rojo": (("rojo",), ("rojo", "sin_color")),
    "final_nueve": (("rojo", "verde", "azul"), ("rojo", "verde", "azul", "sin_color")),
}
BRIGHTNESS_BINS = (0, 60, 100, 140, 256)


@dataclass
class Sample:
    original: str
    session: str
    label: str  # en CLASS_LABELS (etiqueta efectiva)
    color: str
    box: tuple  # (x, y, ancho, alto) en la imagen normalizada
    box_source: str  # percepcion | percepcion_dominante | hsv_ampliado
    crop_margin: float
    crop_px: int
    brightness: float
    sha256: str
    captured_utc: str | None
    review_state: str
    flags: tuple
    index_in_photo: int = 0
    group: str = ""
    normalized: np.ndarray | None = field(default=None, repr=False)
    x: np.ndarray | None = field(default=None, repr=False)
    # M2c (caché de recortes): recorte BGR exacto con ``crop_margin``, contexto BGR
    # con un margen mayor, origen (x1, y1) del contexto en la imagen normalizada y
    # forma (alto, ancho) de esa imagen. ``None`` si no se pidió ``context_margin``.
    crop: np.ndarray | None = field(default=None, repr=False)
    context: np.ndarray | None = field(default=None, repr=False)
    context_origin: tuple | None = None
    image_shape: tuple | None = None

    @property
    def y(self) -> int:
        return CLASS_LABELS.index(self.label)

    @property
    def key(self) -> str:
        return f"{self.original}#{self.index_in_photo}"


@dataclass
class DatasetBuild:
    root: str
    profile: str
    samples: list
    out_of_profile: list
    excluded: dict  # motivo → lista de originales
    corrections_digest: str | None
    corrections_present: bool
    findings: tuple
    groups: dict  # sesión → grupo independiente
    duplicates: list  # pares de originales idénticos (SHA-256)
    crop_margin_values: tuple
    unreviewed_sessions: tuple = ()
    elapsed_s: float = 0.0

    def counts(self, samples=None) -> dict:
        samples = self.samples if samples is None else samples
        out = {}
        for s in samples:
            out.setdefault(s.label, Counter())[s.session] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}

    def summary(self) -> dict:
        return {
            "profile": self.profile,
            "samples": len(self.samples),
            "originals": len({s.original for s in self.samples}),
            "by_class_session": self.counts(),
            "by_color": dict(Counter(s.color for s in self.samples)),
            "by_box_source": dict(Counter(s.box_source for s in self.samples)),
            "groups": dict(self.groups),
            "out_of_profile_originals": len(self.excluded.get("fuera_de_perfil", [])),
            "out_of_profile_crops": len(self.out_of_profile),
            "excluded": {k: len(v) for k, v in self.excluded.items()},
            "duplicates_exact": len(self.duplicates),
            "corrections_present": self.corrections_present,
            "corrections_digest": self.corrections_digest,
            "crop_margin_values": list(self.crop_margin_values),
            "sessions_excluded_unreviewed": list(self.unreviewed_sessions),
            "flags": dict(Counter(f for s in self.samples for f in s.flags)),
            "review_states": dict(Counter(s.review_state for s in self.samples)),
        }


def _sidecar(root: Path) -> dict:
    path = root / "metadata" / "vision_v2.jsonl"
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict) and isinstance(item.get("original"), str):
            out[item["original"]] = item
    return out


def vision_config_for(transform) -> dict:
    """Configuración de visión por defecto + lo guardado con el original."""
    from app.vision_config import defaults

    cfg = defaults()
    for key, value in (transform or {}).items():
        if key in cfg and key != "overlays":
            if isinstance(cfg[key], dict) and isinstance(value, dict):
                merged = copy.deepcopy(cfg[key])
                merged.update(copy.deepcopy(value))
                cfg[key] = merged
            else:
                cfg[key] = copy.deepcopy(value)
    return cfg


def _wide_red_boxes(normalized, cfg):
    from ai.transforms import digital

    image = digital(normalized, cfg["digital"])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for r in WIDE_RED:
        mask |= cv2.inRange(hsv, np.array(r[:3]), np.array(r[3:]))
    for operation, size in ((cv2.MORPH_OPEN, cfg["open_kernel"]),
                            (cv2.MORPH_CLOSE, cfg["close_kernel"])):
        mask = cv2.morphologyEx(mask, operation, np.ones((size, size), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if cfg["min_area"] <= area <= cfg["max_area_ratio"] * w * h:
            found.append((area, tuple(int(v) for v in cv2.boundingRect(contour))))
    found.sort(key=lambda a: -a[0])
    return found


def _dominant(found):
    """Caja única o dominante de una lista ``[(área, caja)]`` ordenada; si no, None."""
    if len(found) == 1:
        return found[0][1]
    if len(found) > 1 and found[0][0] >= DOMINANCE * found[1][0]:
        return found[0][1]
    return None


def locate(image_bgr, transform, label, color, detector=None):
    """``(normalized, [(caja, origen)], motivo)`` para un original.

    Positivos: una caja (única o dominante). ``no_objetivo``: hasta
    ``MAX_NEGATIVE_CROPS`` cajas (todo candidato coloreado es un negativo).
    ``detector`` opcional: ``None`` conserva el comportamiento por defecto
    (``Perception`` con HSV + respaldo ``WIDE_RED``); si se pasa un nombre
    (``"hsv_rangos"`` | ``"robusto"``) o un invocable ``(cfg) -> processor``,
    se usa ese detector sin alterar el comportamiento por defecto.
    """
    from ai.perception import Perception, create_perception
    from app.models import Frame

    cfg = vision_config_for(transform)
    if detector is None:
        processor = Perception(cfg)
        use_wide_red = True
    elif callable(detector):
        processor = detector(cfg)
        use_wide_red = False
    elif isinstance(detector, str):
        cfg = copy.deepcopy(cfg)
        cfg["detector"] = detector
        processor = create_perception(cfg)
        use_wide_red = detector == "hsv_rangos"
    else:
        raise ValueError(f"detector inválido: {detector!r}")
    result = processor.process(Frame(0, time.monotonic(), image_bgr, 0.0, "offline",
                                     "camara_real"))
    normalized = result.normalized
    objects = [o for o in result.observation.objects if o.valid]
    negative = label == "no_objetivo"
    if negative and color == "sin_color":
        same = objects
    else:
        same = [o for o in objects if o.color == color]
    found = sorted(((float(o.area), tuple(int(v) for v in o.box)) for o in same),
                   key=lambda a: -a[0])
    if negative and found:
        return normalized, [(b, "percepcion") for _, b in found[:MAX_NEGATIVE_CROPS]], ""
    box = _dominant(found)
    if box is not None:
        return normalized, [(box, "percepcion" if len(found) == 1 else "percepcion_dominante")], ""
    if found:
        return normalized, [], "varios_candidatos_sin_dominante"
    if not use_wide_red or color != "rojo":
        return normalized, [], "sin_candidato"
    wide = _wide_red_boxes(normalized, cfg)
    if negative and wide:
        return normalized, [(b, "hsv_ampliado") for _, b in wide[:MAX_NEGATIVE_CROPS]], ""
    box = _dominant(wide)
    if box is not None:
        return normalized, [(box, "hsv_ampliado")], ""
    return normalized, [], ("varios_candidatos_sin_dominante" if wide else "sin_candidato")


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_samples(root, profile="inicial_rojo", spec=None, keep_normalized=True,
                  with_out_of_profile=True, accepted_only=True,
                  exclude_unreviewed_sessions=True, context_margin=None) -> DatasetBuild:
    """Construye las muestras del perfil (solo lectura). Ver docstring del módulo.

    ``context_margin`` (M2c): si se da, cada muestra guarda además su recorte BGR
    exacto (``crop``) y un contexto BGR con ese margen (``context``,
    ``context_origin``, ``image_shape``) para la caché de recortes; combínalo con
    ``keep_normalized=False`` para no retener las imágenes completas en memoria.

    ``accepted_only``: solo fotos con ``review_state == "aceptada"`` (las
    ``sin_revisar`` se excluyen y se informan). ``exclude_unreviewed_sessions``:
    una sesión con ALGUNA foto ``sin_revisar`` (p. ej. una ``sesion_06`` recién
    capturada) se excluye completa hasta que su revisión termine.
    """
    from dataset.labels import resolve

    if profile not in PROFILES:
        raise ValueError(f"Perfil desconocido: {profile!r}")
    spec = PreprocessSpec() if spec is None else spec
    started = time.monotonic()
    root = Path(root).resolve()
    resolution = resolve(root)  # lectura pura (no consistent()/recover())
    sidecar = _sidecar(root)
    positive_colors, negative_colors = PROFILES[profile]
    samples, out_of_profile = [], []
    excluded: dict[str, list] = {}
    margins = set()

    def exclude(reason, original):
        excluded.setdefault(reason, []).append(original)

    unreviewed_sessions = {
        str(r.get("session")) for r in resolution.records
        if r.get("source") == "camara_real" and r.get("review_state") not in ("aceptada", "rechazada")
    } if exclude_unreviewed_sessions else set()

    for record in resolution.records:
        original = record["original"]
        label, color = record.get("shape"), record.get("color")
        if record.get("source") != "camara_real":
            exclude("no_camara_real", original)
            continue
        if record.get("review_state") == "rechazada":
            exclude("rechazada", original)
            continue
        if str(record.get("session")) in unreviewed_sessions:
            exclude("sesion_con_revision_incompleta", original)
            continue
        if accepted_only and record.get("review_state") != "aceptada":
            exclude("no_aceptada:" + str(record.get("review_state")), original)
            continue
        if label not in CLASS_LABELS:
            exclude("etiqueta_desconocida", original)
            continue
        in_profile = (color in positive_colors) if label in SHAPES else (color in negative_colors)
        if not in_profile:
            exclude("fuera_de_perfil", original)
            if not with_out_of_profile or label not in SHAPES:
                continue
        if not record.get("file_exists", True):
            exclude("archivo_ausente", original)
            continue
        path = root / original
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            exclude("no_decodificable", original)
            continue
        transform = (sidecar.get(original) or {}).get("transform") or {}
        margin = float(transform.get("crop_margin", vision_config_for({})["crop_margin"]))
        normalized, boxes, reason = locate(image, transform, label, color)
        if not boxes:
            prefix = "" if in_profile else "fuera_de_perfil_"
            exclude(prefix + "sin_recorte:" + reason, original)
            continue
        margins.add(margin)
        digest = hashlib.sha256(data).hexdigest()
        for index, (box, source) in enumerate(boxes):
            crop, _ = crop_from_box(normalized, box, margin)
            if context_margin is not None:
                context, (cx1, cy1, _, _) = crop_from_box(normalized, box, context_margin)
                context_extra = dict(crop=crop, context=context, context_origin=(cx1, cy1),
                                     image_shape=tuple(int(v) for v in normalized.shape[:2]))
            else:
                context_extra = {}
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sample = Sample(
                original=original,
                session=str(record.get("session")),
                label=label,
                color=str(color),
                box=box,
                box_source=source,
                crop_margin=margin,
                crop_px=int(min(crop.shape[:2])),
                brightness=float(gray.mean()),
                sha256=digest,
                captured_utc=record.get("captured_utc"),
                review_state=str(record.get("review_state")),
                flags=tuple(record.get("flags") or ()),
                index_in_photo=index,
                normalized=normalized if keep_normalized else None,
                x=classifier_input(crop, spec),
                **context_extra,
            )
            (samples if in_profile else out_of_profile).append(sample)

    # Grupos independientes: sesiones unidas por duplicados exactos (SHA-256 del
    # original). Un original y sus recortes viajan siempre juntos (mismo original).
    sessions = sorted({s.session for s in samples + out_of_profile})
    uf = _UnionFind(sessions)
    first, duplicates = {}, []
    for s in samples + out_of_profile:
        if s.index_in_photo:
            continue
        if s.sha256 in first and first[s.sha256].original != s.original:
            duplicates.append((first[s.sha256].original, s.original))
            uf.union(first[s.sha256].session, s.session)
        else:
            first.setdefault(s.sha256, s)
    groups = {s: uf.find(s) for s in sessions}
    for s in samples + out_of_profile:
        s.group = groups[s.session]
    build = DatasetBuild(
        root=str(root),
        profile=profile,
        samples=samples,
        out_of_profile=out_of_profile,
        excluded=excluded,
        corrections_digest=resolution.corrections_digest,
        corrections_present=resolution.corrections_present,
        findings=tuple(resolution.findings),
        groups=groups,
        duplicates=duplicates,
        crop_margin_values=tuple(sorted(margins)),
        unreviewed_sessions=tuple(sorted(unreviewed_sessions)),
    )
    build.elapsed_s = round(time.monotonic() - started, 2)
    return build


def class_groups(samples) -> dict:
    """Clase → conjunto de grupos independientes en los que aparece."""
    out = {label: set() for label in CLASS_LABELS}
    for s in samples:
        out[s.label].add(s.group)
    return out


def brightness_bin(value: float) -> str:
    for low, high in zip(BRIGHTNESS_BINS, BRIGHTNESS_BINS[1:]):
        if low <= value < high:
            return f"{low}-{high - 1}"
    return "desconocido"
