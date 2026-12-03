"""Originales y derivados con registro completo o recuperación explícita."""

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import time
import uuid
import cv2
from dataset.storage import commit, consistent, root_lock
from app.video_diagnostics import VideoDiagnostics

SHAPES = ("cubo", "cilindro", "prisma_triangular")
CAPTURE_SHAPES = SHAPES + ("no_objetivo",)
COLORS = ("rojo", "verde", "azul")
CAPTURE_COLORS = COLORS + ("sin_color",)
FIELDS = (
    "image",
    "shape",
    "color",
    "session",
    "captured_utc",
    "frame_id",
    "received_monotonic",
    "age_at_save_s",
    "width",
    "height",
    "source",
)


class DatasetCapture:
    def __init__(self, destination):
        self.root = Path(destination)
        self.diagnostics = VideoDiagnostics()
        self.lock = root_lock(self.root)
        with consistent(self.root):
            pass

    def _validate(self, frame, shape, color, session, max_age, source):
        if shape not in CAPTURE_SHAPES or color not in (
            CAPTURE_COLORS if shape == "no_objetivo" else COLORS
        ):
            raise ValueError("Forma o color inválidos")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session):
            raise ValueError("Sesión: 1–64 letras ASCII, números, guion o guion bajo")
        if not 0 <= time.monotonic() - frame.received_at <= max_age:
            raise ValueError("Fotograma atrasado; capture uno nuevo")
        if source not in ("camara_real", "fixture_prueba"):
            raise ValueError("Fuente no reconocida")

    def _png(self, image):
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise OSError("No se pudo codificar PNG")
        return data.tobytes()

    def _manifest(self, name, frame, shape, color, session, source):
        path = self.root / "metadata/manifest.csv"
        previous = path.read_bytes() if path.exists() else b""
        if previous:
            header = next(csv.reader(io.StringIO(previous.decode("utf-8"))))
            if tuple(header) != FIELDS:
                raise ValueError("Manifiesto previo incompatible; no se modificó")
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not previous:
            writer.writeheader()
        h, w = frame.image.shape[:2]
        writer.writerow(
            dict(
                zip(
                    FIELDS,
                    [
                        name,
                        shape,
                        color,
                        session,
                        datetime.now(timezone.utc).isoformat(),
                        frame.id,
                        frame.received_at,
                        time.monotonic() - frame.received_at,
                        w,
                        h,
                        source,
                    ],
                )
            )
        )
        if previous and not previous.endswith((b"\n", b"\r")):
            previous += b"\n"
        return previous + stream.getvalue().encode("utf-8")

    def _invalidate_split(self, files):
        if (self.root / "metadata/split_sessions.json").exists():
            files["metadata/split_sessions.json"] = json.dumps(
                {
                    "valid": False,
                    "reason": "Dataset o revisión cambió; preparar división nuevamente",
                }
            ).encode("utf-8")

    def save_record(
        self, frame, shape, color, session, config, guard=lambda: None, metadata=None
    ):
        from ai.perception import Perception
        from ai.transforms import crop_bounds
        from dataset.quality import measure

        max_age = config["frame_max_age_s"]
        started = time.perf_counter()
        self.diagnostics.sample('capture_candidate_age_s', time.monotonic()-frame.received_at)
        self._validate(frame, shape, color, session, max_age, frame.source)
        guard()
        result = Perception(config["vision"]).process(frame)
        self.diagnostics.sample('capture_perception_ms', (time.perf_counter()-started)*1000)
        with consistent(self.root):
            # La calidad solo usa huellas históricas. review() resuelve y consulta
            # cada ruta del dataset (y sus revisiones), O(n) operaciones de disco
            # que pueden agotar la frescura antes de empezar la transacción.
            # Se conserva la última entrada por original, igual que en review().
            sidecar = self.root / "metadata/vision_v2.jsonl"
            previous = {}
            if sidecar.exists():
                for line in sidecar.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        entry = json.loads(line)
                        previous[entry["original"]] = entry.get("quality")
            quality = measure(
                frame.image,
                config["dataset_options"],
                result.observation.objects,
                [q for q in previous.values() if q],
            )
            if quality["rejections"]:
                raise ValueError("; ".join(quality["rejections"]))
            identity = uuid.uuid4().hex
            name = f"images/{shape}/{session}/{identity}.png"
            record = {
                "schema_version": 2,
                "id": identity,
                "original": name,
                "frame_id": frame.id,
                "camera_generation": frame.generation,
                "source": frame.source,
                "shape": shape,
                "color": color,
                "session": session,
                "received_at": frame.received_at,
                "transform": config["vision"],
                "quality": quality,
                "review": "sin_revisar",
                "crop": None,
                "roi": None,
                "capture_context": validate_context(metadata or {}),
                "profile_name": config["vision"]["profile_name"],
                "negative_kind": (
                    (
                        "candidato_coloreado"
                        if result.observation.objects
                        else "fotografia_sin_candidato"
                    )
                    if shape == "no_objetivo"
                    else None
                ),
            }
            files = {name: self._png(frame.image)}
            candidates = [
                o
                for o in result.observation.objects
                if o.color == color or (shape == "no_objetivo" and color == "sin_color")
            ]
            if len(candidates) == 1:
                target = candidates[0]
                x1, y1, x2, y2 = crop_bounds(
                    target.box,
                    result.observation.dimensions,
                    config["vision"]["crop_margin"],
                )
                cp = f"derived/{shape}/{session}/{identity}.png"
                files[cp] = self._png(result.normalized[y1:y2, x1:x2])
                record.update(crop=cp, roi=[x1, y1, x2, y2])
            else:
                quality["warnings"].append(
                    "Varias figuras del color etiquetado: seleccionar y revisar manualmente; recorte omitido"
                    if candidates
                    else "No hay candidato inequívoco del color etiquetado; recorte omitido"
                )
            files["metadata/manifest.csv"] = self._manifest(
                name, frame, shape, color, session, frame.source
            )
            sidecar = self.root / "metadata/vision_v2.jsonl"
            old = sidecar.read_bytes() if sidecar.exists() else b""
            if old and not old.endswith(b"\n"):
                old += b"\n"
            files["metadata/vision_v2.jsonl"] = old + (
                json.dumps(record, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            self._invalidate_split(files)

            def check():
                self._validate(frame, shape, color, session, max_age, frame.source)
                guard()

            prepared = time.perf_counter()
            self.diagnostics.sample('capture_preparation_ms', (prepared-started)*1000)
            commit(self.root, files, check)
            self.diagnostics.sample('capture_commit_ms', (time.perf_counter()-prepared)*1000)
            self.diagnostics.sample('capture_total_ms', (time.perf_counter()-started)*1000)
            self.diagnostics.event('captures_saved')
            return self.root / name, record

    def save(self, frame, shape, color, session, max_age=0.8, source="camara_real"):
        self._validate(frame, shape, color, session, max_age, source)
        with consistent(self.root):
            name = f"images/{shape}/{session}/{uuid.uuid4().hex}.png"
            files = {
                name: self._png(frame.image),
                "metadata/manifest.csv": self._manifest(
                    name, frame, shape, color, session, source
                ),
            }
            self._invalidate_split(files)
            commit(
                self.root,
                files,
                lambda: self._validate(frame, shape, color, session, max_age, source),
            )
            return self.root / name

    def counts(self):
        from dataset.tools import originals

        result = dict.fromkeys(SHAPES, 0)
        for row in originals(self.root):
            if row.get("shape") in result:
                result[row["shape"]] += 1
        return result


def validate_context(metadata):
    if not isinstance(metadata, dict) or set(metadata) - {
        "distance",
        "perspective",
        "lighting",
        "shade",
    }:
        raise ValueError("Metadatos de captura inválidos")
    if any(not isinstance(v, str) or len(v) > 200 for v in metadata.values()):
        raise ValueError("Metadatos: texto de hasta 200 caracteres")
    return dict(metadata)
