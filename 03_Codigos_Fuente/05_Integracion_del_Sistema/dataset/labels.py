"""Capa aditiva de correcciones de etiquetas: lectura PURA y resolución única.

Este módulo es el **único punto** que decide la etiqueta efectiva (forma, color,
tipo de negativo, marcas y estado de revisión) de cada original. No escribe
nada: no llama a ``consistent()`` ni a ``recover()`` (ambas escriben) y, si hay
una transacción pendiente en ``metadata/transactions``, muestra el estado que
dejaría ``recover()`` leyendo las copias del journal, sin ejecutarlo.

La ruta física de una foto nunca cambia de carpeta, por lo que la etiqueta
efectiva **nunca** se deriva de la ruta: sale del manifiesto/sidecar y de los
eventos de ``metadata/label_corrections.jsonl``.
"""

from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from types import MappingProxyType

from dataset.capture import CAPTURE_COLORS, CAPTURE_SHAPES, COLORS
from dataset.storage import root_lock, safe_path
from dataset.tools import STATES

CORRECTIONS = "metadata/label_corrections.jsonl"
TOOL_VERSION = "m0b-1"
KINDS = ("label", "flags", "review", "revert")
SHAPES = CAPTURE_SHAPES  # cubo, cilindro, prisma_triangular, no_objetivo
POSITIVE_COLORS = COLORS  # rojo, verde, azul
ALL_COLORS = CAPTURE_COLORS  # + sin_color (solo no_objetivo)
NEGATIVE_KINDS = (
    "objeto_rojo_ajeno",
    "figura_parcial_o_ocluida",
    "mano_o_persona",
    "fondo",
    "otro",
)
FLAGS = (
    "iluminacion_deficiente",
    "sobreexpuesta",
    "desenfocada",
    "objeto_ausente_o_parcial",
    "ocluida_por_mano",
    "fondo_confuso",
    "orientacion_dudosa",
    "duplicada_rafaga",
)
REVIEW_STATES = STATES  # sin_revisar, aceptada, rechazada

# Formato de intercambio con M0 (dataset/inventory.py::SUSPECT_COLUMNS).
SUSPECT_COLUMNS = (
    "original",
    "reason",
    "detail",
    "severity",
    "session",
    "shape",
    "color",
    "review_state",
)
# Motivo que M0 emite por FORMA (no por imagen): se trata como aviso global.
GLOBAL_SUSPECT_REASONS = ("forma_confundida_con_sesion",)
# Prioridad de la cola de revisión (menor = antes). Los pares cubo↔cilindro de
# la misma toma y el color discrepante van primero: son indicios directos de
# etiqueta incorrecta. No se definen umbrales propios: solo se ordena lo que M0
# ya marcó.
PAIR_CUBE_CYLINDER = "par_cubo_cilindro_misma_toma"
PAIR_OTHER = "par_formas_distintas_misma_toma"
SUSPECT_TIERS = {
    PAIR_CUBE_CYLINDER: 0,
    "color_discrepante": 1,
    PAIR_OTHER: 2,
    "iluminacion_atipica": 3,
    "duplicado_ráfaga": 4,
}
UNKNOWN_TIER = 5
SEVERITY_RANK = {"alta": 0, "media": 1, "baja": 2}

_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# M0 actual: "misma toma que <ruta> (grupo de N; ...)". Versión previa:
# "...; representante <ruta>".
_LEADER = (
    re.compile(r"misma toma que (.+?) \(grupo"),
    re.compile(r"representante (\S.*?)\s*$"),
)


class SuspectFormatError(ValueError):
    """sospechosas.csv no tiene el formato de intercambio de M0."""


# ---------------------------------------------------------------------------
# Validación (compartida por lector y escritor)
# ---------------------------------------------------------------------------


def label_problem(shape, color, negative_kind):
    """Devuelve el motivo por el que la etiqueta es inválida, o None."""
    if shape not in SHAPES:
        return f"Forma inválida: {shape!r} (válidas: {', '.join(SHAPES)})"
    if shape == "no_objetivo":
        if color not in ALL_COLORS:
            return f"Color inválido: {color!r} (válidos: {', '.join(ALL_COLORS)})"
        if negative_kind not in NEGATIVE_KINDS:
            return "no_objetivo exige negative_kind: " + ", ".join(NEGATIVE_KINDS)
    else:
        if color not in POSITIVE_COLORS:
            return (
                f"Color inválido para {shape}: {color!r} "
                f"(válidos: {', '.join(POSITIVE_COLORS)})"
            )
        if negative_kind not in (None, ""):
            return "Una forma positiva no admite negative_kind"
    return None


def flags_problem(values):
    if not isinstance(values, (list, tuple)) or not all(
        isinstance(v, str) for v in values
    ):
        return "Las marcas deben ser una lista de textos"
    unknown = [v for v in values if v not in FLAGS]
    if unknown:
        return f"Marca desconocida: {', '.join(unknown)} (válidas: {', '.join(FLAGS)})"
    return None


def event_problem(event):
    """Valida la estructura de un evento; None si es válido."""
    if not isinstance(event, dict):
        return "no es un objeto JSON"
    for key in ("event_id", "utc", "original", "original_sha256", "kind"):
        if not isinstance(event.get(key), str):
            return f"falta o no es texto: {key}"
    if not _HEX32.fullmatch(event["event_id"]):
        return "event_id no es uuid4 hex"
    if not _HEX64.fullmatch(event["original_sha256"]):
        return "original_sha256 no es SHA-256 hex"
    kind = event["kind"]
    if kind not in KINDS:
        return f"kind desconocido: {kind!r}"
    if kind == "label":
        return label_problem(
            event.get("shape"), event.get("color"), event.get("negative_kind")
        )
    if kind == "flags":
        for key in ("set", "clear"):
            problem = flags_problem(event.get(key, []))
            if problem:
                return problem
        if set(event.get("set", [])) & set(event.get("clear", [])):
            return "una marca no puede activarse y desactivarse a la vez"
        return None
    if kind == "review":
        if event.get("state") not in REVIEW_STATES:
            return f"estado de revisión inválido: {event.get('state')!r}"
        return None
    target = event.get("target_event_id")
    if not isinstance(target, str) or not _HEX32.fullmatch(target):
        return "revert sin target_event_id válido"
    return None


# ---------------------------------------------------------------------------
# Lectura sin escritura (vista equivalente a recover())
# ---------------------------------------------------------------------------


class _View:
    """Lee archivos del dataset como los dejaría recover(), sin ejecutarlo."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.overrides = {}
        self.findings = []
        self.pending = False
        folder = self.root / "metadata" / "transactions"
        if not folder.is_dir():
            return
        # Mismo orden que recover(): journals ordenados; el último gana.
        for journal in sorted(folder.glob("*.json")):
            tx = journal.parent / journal.stem
            if (tx / "committed").exists():
                continue  # confirmada: los archivos vigentes ya son los finales
            try:
                record = json.loads(journal.read_text(encoding="utf-8"))
                metadata = dict(record["metadata"])
                created = list(record["created"])
            except (OSError, ValueError, KeyError, TypeError):
                self.findings.append(
                    f"Journal ilegible en metadata/transactions/{journal.name}; "
                    "se leen los archivos vigentes"
                )
                continue
            self.pending = True
            self.findings.append(
                "Transacción pendiente sin confirmar: se muestra el estado previo "
                "(solo lectura; la próxima escritura ejecutará recover())"
            )
            for name, backup in metadata.items():
                try:
                    self.overrides[name] = (
                        None
                        if backup is None
                        else safe_path(self.root, backup).read_bytes()
                    )
                except (OSError, ValueError):
                    self.findings.append(f"Copia de journal ilegible para {name}")
            for name in created:
                self.overrides[name] = None

    def read(self, relative):
        if relative in self.overrides:
            return self.overrides[relative]
        path = safe_path(self.root, relative)
        try:
            return path.read_bytes() if path.is_file() else None
        except OSError:
            return None

    def exists(self, relative):
        if relative in self.overrides:
            return self.overrides[relative] is not None
        try:
            return safe_path(self.root, relative).is_file()
        except ValueError:
            return False

    def sha256(self, relative):
        data = self.read(relative)
        return None if data is None else hashlib.sha256(data).hexdigest()


def _text(data, name, findings):
    if data is None:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        findings.append(f"{name} no es UTF-8 válido; se ignora")
        return None


def parse_events(data, findings=None, pending=()):
    """Eventos válidos en orden de archivo; las líneas inválidas son hallazgos.

    ``pending``: eventos (dicts) aún no escritos que se simulan al final.
    """
    findings = [] if findings is None else findings
    text = _text(data, CORRECTIONS, findings) or ""
    events, seen = [], set()
    lines = [(n, line) for n, line in enumerate(text.splitlines(), 1)]
    lines += [("simulado", e) for e in pending]
    for number, line in lines:
        if isinstance(line, dict):
            event = dict(line)
        elif not line.strip():
            continue
        else:
            try:
                event = json.loads(line)
            except ValueError:
                findings.append(f"{CORRECTIONS}: línea {number} no es JSON; se ignora")
                continue
        problem = event_problem(event)
        if problem:
            findings.append(f"{CORRECTIONS}: línea {number} inválida ({problem})")
            continue
        if event["event_id"] in seen:
            findings.append(
                f"{CORRECTIONS}: línea {number} repite event_id {event['event_id']}"
            )
            continue
        if event["kind"] == "revert" and event["target_event_id"] not in seen:
            findings.append(
                f"{CORRECTIONS}: línea {number} revierte un evento inexistente o "
                "posterior; se ignora"
            )
            continue
        seen.add(event["event_id"])
        events.append(event)
    return events, findings


@dataclass(frozen=True)
class Resolution:
    records: tuple
    events: tuple
    findings: tuple
    stale: tuple
    corrections_present: bool
    corrections_digest: str | None
    pending_transaction: bool

    def by_original(self):
        return {r["original"]: r for r in self.records}


def _freeze(record):
    return MappingProxyType(record)


def _base_records(root, view, findings):
    """Mismo conjunto y valores que dataset.tools.review(), sin escribir."""
    records = {}
    sidecar = _text(view.read("metadata/vision_v2.jsonl"), "vision_v2.jsonl", findings)
    for number, line in enumerate((sidecar or "").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            findings.append(f"vision_v2.jsonl: línea {number} no es JSON; se ignora")
            continue
        if not isinstance(item, dict) or not isinstance(item.get("original"), str):
            findings.append(f"vision_v2.jsonl: línea {number} sin original; se ignora")
            continue
        records[item["original"]] = item
    manifest_rows = {}
    text = _text(view.read("metadata/manifest.csv"), "manifest.csv", findings)
    if text:
        for row in csv.DictReader(io.StringIO(text, newline="")):
            image = row.get("image") or ""
            try:
                safe_path(root, image)
            except ValueError:
                findings.append(f"manifest.csv: ruta fuera del dataset: {image!r}")
                continue
            manifest_rows.setdefault(image, row)
            if row.get("source") == "camara_real":
                records.setdefault(
                    image,
                    dict(row, original=image, crop=None, roi=None, quality=None),
                )
    reviews_text = _text(view.read("metadata/reviews.json"), "reviews.json", findings)
    try:
        states = json.loads(reviews_text) if reviews_text else {}
        if not isinstance(states, dict):
            raise ValueError
    except ValueError:
        findings.append("reviews.json ilegible; se asume sin_revisar")
        states = {}
    base = []
    for name, item in records.items():
        try:
            safe_path(root, name)
        except ValueError:
            findings.append(f"vision_v2.jsonl: ruta fuera del dataset: {name!r}")
            continue
        manifest = manifest_rows.get(name, {})
        state = states.get(name, {})
        review_state = (
            state.get("state") if isinstance(state, dict) else None
        ) or item.get("review", "sin_revisar")
        quality = item.get("quality") if isinstance(item.get("quality"), dict) else {}
        transform = item.get("transform") if isinstance(item.get("transform"), dict) else None
        base.append(
            {
                "original": name,
                "derived": item.get("crop"),
                "session": item.get("session"),
                "captured_utc": manifest.get("captured_utc") or None,
                "source": item.get("source"),
                "shape": item.get("shape"),
                "color": item.get("color"),
                "negative_kind": item.get("negative_kind"),
                "flags": (),
                "review_state": review_state,
                "corrected": False,
                "original_label": MappingProxyType(
                    {
                        "shape": manifest.get("shape", item.get("shape")),
                        "color": manifest.get("color", item.get("color")),
                    }
                ),
                "history_len": 0,
                # Campos auxiliares de solo lectura (presentación y validación).
                "registered": name in manifest_rows,
                "file_exists": view.exists(name),
                "brightness": quality.get("brightness_mean"),
                "sharpness": quality.get("sharpness_laplacian"),
                "transform": (
                    MappingProxyType(
                        {
                            k: transform.get(k)
                            for k in ("rotation", "flip_horizontal", "flip_vertical")
                        }
                    )
                    if transform
                    else None
                ),
            }
        )
    return base


def resolve(root, pending_events=()):
    """Resuelve la etiqueta efectiva de todos los originales (solo lectura).

    Reglas: el último evento aplicado gana por campo; un ``revert`` aplicado
    anula su objetivo (revertir un revert lo reactiva); un evento cuyo
    ``original_sha256`` no coincide con el archivo actual queda ``desfasado`` y
    no se aplica. El orden es el del archivo, no el de los relojes. Sin archivo
    de correcciones el resultado coincide con ``dataset.tools.review()``.
    """
    root = Path(root).resolve()
    with root_lock(root):
        view = _View(root)
        findings = list(view.findings)
        base = _base_records(root, view, findings)
        data = view.read(CORRECTIONS)
        events, findings = parse_events(data, findings, pending_events)
    digest = None if data is None else hashlib.sha256(data).hexdigest()
    known = {r["original"] for r in base}
    hashes = {}

    def current_hash(original):
        if original not in hashes:
            hashes[original] = view.sha256(original) if view.exists(original) else None
        return hashes[original]

    stale = set()
    for event in events:
        if event["original"] not in known:
            findings.append(
                f"Evento {event['event_id']} sobre original no registrado: "
                f"{event['original']}"
            )
            stale.add(event["event_id"])
        elif current_hash(event["original"]) != event["original_sha256"]:
            stale.add(event["event_id"])
            findings.append(
                f"Evento {event['event_id']} desfasado: la imagen "
                f"{event['original']} cambió o falta; no se aplica"
            )
    # Actividad: un evento está aplicado si no está desfasado y ningún revert
    # aplicado lo apunta. Los revert solo apuntan hacia atrás, así que basta
    # recorrer el archivo de atrás hacia delante.
    applied, reverters = {}, {}
    for event in reversed(events):
        identity = event["event_id"]
        applied[identity] = identity not in stale and not any(
            applied[r] for r in reverters.get(identity, ())
        )
        if event["kind"] == "revert":
            reverters.setdefault(event["target_event_id"], []).append(identity)
    for target, ids in reverters.items():
        if sum(applied[i] for i in ids) > 1:
            findings.append(f"Evento {target} revertido varias veces (redundante)")
    per_original = {}
    for event in events:
        per_original.setdefault(event["original"], []).append(event)
    records = []
    for record in base:
        history = per_original.get(record["original"], [])
        record["history_len"] = len(history)
        flags = set()
        labelled, last_review = False, None
        before = (record["shape"], record["color"], record["negative_kind"])
        for event in history:
            if not applied[event["event_id"]] or event["kind"] == "revert":
                continue
            if event["kind"] == "label":
                labelled = True
                record["shape"] = event["shape"]
                record["color"] = event["color"]
                record["negative_kind"] = (
                    event.get("negative_kind") if event["shape"] == "no_objetivo" else None
                )
            elif event["kind"] == "flags":
                flags |= set(event.get("set", []))
                flags -= set(event.get("clear", []))
            else:
                last_review = event["state"]
        record["flags"] = tuple(f for f in FLAGS if f in flags)
        record["corrected"] = labelled and (
            (record["shape"], record["color"], record["negative_kind"]) != before
        )
        if last_review is not None and last_review != record["review_state"]:
            findings.append(
                f"Revisión de {record['original']} cambiada fuera de la herramienta "
                f"({record['review_state']}); manda reviews.json"
            )
        records.append(_freeze(record))
    frozen_events = tuple(
        MappingProxyType(
            dict(
                e,
                status=(
                    "desfasado"
                    if e["event_id"] in stale
                    else "aplicado" if applied[e["event_id"]] else "revertido"
                ),
            )
        )
        for e in events
    )
    return Resolution(
        records=tuple(records),
        events=frozen_events,
        findings=tuple(findings),
        stale=tuple(e["event_id"] for e in events if e["event_id"] in stale),
        corrections_present=data is not None,
        corrections_digest=digest,
        pending_transaction=view.pending,
    )


def effective_records(root):
    """Lista inmutable de registros efectivos: lo que deben consumir M2/entrenamiento.

    Cada registro: original, derived, session, captured_utc, source, shape,
    color, negative_kind, flags, review_state, corrected, original_label,
    history_len (+ registered, file_exists, brightness, sharpness, transform).
    Filtrar ``source == "camara_real"`` y excluir ``review_state == "rechazada"``
    es responsabilidad del consumidor, igual que hace split_sessions.
    """
    return resolve(root).records


def describe_event(event):
    """Texto breve de un evento para historial (CLI y pestaña)."""
    kind = event["kind"]
    if kind == "label":
        before = event.get("from") or {}
        text = f"{before.get('shape')}/{before.get('color')} → {event['shape']}/{event['color']}"
        return text + (f" ({event['negative_kind']})" if event.get("negative_kind") else "")
    if kind == "flags":
        parts = []
        if event.get("set"):
            parts.append("+" + ",".join(event["set"]))
        if event.get("clear"):
            parts.append("−" + ",".join(event["clear"]))
        return "marcas " + " ".join(parts)
    if kind == "review":
        return f"revisión {event.get('from')} → {event['state']}"
    return f"deshace {event.get('target_kind', 'evento')} {event['target_event_id'][:8]}"


def summarize(resolution):
    """Conteos de la etiqueta efectiva (solo lectura) para CLI y pestaña."""

    def count(key):
        result = {}
        for r in resolution.records:
            value = r[key] if r[key] is not None else "sin dato"
            result[value] = result.get(value, 0) + 1
        return dict(sorted(result.items()))

    flags = {f: sum(f in r["flags"] for r in resolution.records) for f in FLAGS}
    accepted = {}
    for r in resolution.records:
        entry = accepted.setdefault(r["shape"], {"aceptadas": 0, "total": 0})
        entry["total"] += 1
        entry["aceptadas"] += r["review_state"] == "aceptada"
    return {
        "total": len(resolution.records),
        "revisadas": sum(r["review_state"] != "sin_revisar" for r in resolution.records),
        "por_forma": count("shape"),
        "por_color": count("color"),
        "por_sesion": count("session"),
        "por_estado": count("review_state"),
        "por_fuente": count("source"),
        "cobertura_aceptadas": dict(sorted(accepted.items(), key=lambda i: str(i[0]))),
        "corregidas": sum(r["corrected"] for r in resolution.records),
        "con_marcas": sum(bool(r["flags"]) for r in resolution.records),
        "marcas": flags,
        "eventos": len(resolution.events),
        "desfasados": len(resolution.stale),
        "hallazgos": len(resolution.findings),
        "transaccion_pendiente": resolution.pending_transaction,
        "corrections_digest": resolution.corrections_digest,
    }


# ---------------------------------------------------------------------------
# Importación de sospechosas.csv (M0)
# ---------------------------------------------------------------------------


def _leader(detail):
    for pattern in _LEADER:
        found = pattern.search(detail or "")
        if found:
            return found.group(1).strip()
    return None


def read_suspects(source, labels=None):
    """Lee sospechosas.csv de M0 y construye la cola priorizada.

    ``source``: ruta o bytes. ``labels``: {original: forma efectiva}; si se da,
    las filas de originales desconocidos se reportan y se omiten.

    - ``forma_confundida_con_sesion`` es un aviso por FORMA: va a
      ``global_warnings`` y no genera entradas por imagen.
    - Un ``duplicado_ráfaga`` cuyo representante tiene otra forma efectiva es un
      par de la misma toma con etiquetas incompatibles: cubo↔cilindro primero.
    """
    data = Path(source).read_bytes() if not isinstance(source, bytes) else source
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SuspectFormatError("sospechosas.csv no es UTF-8") from exc
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise SuspectFormatError("sospechosas.csv está vacío (sin encabezado)")
    header = tuple(c.strip() for c in rows[0])
    if header != SUSPECT_COLUMNS:
        raise SuspectFormatError(
            "Encabezado de sospechosas.csv inesperado. Se esperaba: "
            + ",".join(SUSPECT_COLUMNS)
            + " · se encontró: "
            + ",".join(header)
        )
    findings, entries = [], []
    for number, values in enumerate(rows[1:], 2):
        if not any(v.strip() for v in values):
            continue
        if len(values) != len(SUSPECT_COLUMNS):
            findings.append(f"sospechosas.csv: fila {number} con columnas incorrectas")
            continue
        entries.append(dict(zip(SUSPECT_COLUMNS, values), line=number))
    known_shapes = dict(labels or {})
    for entry in entries:
        known_shapes.setdefault(entry["original"], entry["shape"])

    def shape_of(original):
        if labels is not None:
            return labels.get(original)
        return known_shapes.get(original)

    global_warnings = {}
    queue = {}

    def add(original, reason, severity, detail, entry=None, pair=None, session=""):
        if labels is not None and original not in labels:
            findings.append(
                f"sospechosas.csv: {original} no está registrado en el dataset actual"
            )
            return
        item = queue.setdefault(
            original,
            {
                "original": original,
                "reasons": [],
                "details": [],
                "severities": [],
                "pair_with": set(),
                "session": entry["session"] if entry else session,
                "shape": shape_of(original) or (entry["shape"] if entry else ""),
                "color": entry["color"] if entry else "",
            },
        )
        if entry and not item["session"]:
            item.update(session=entry["session"], color=entry["color"])
        if reason not in item["reasons"]:
            item["reasons"].append(reason)
        item["details"].append(f"{reason}: {detail}")
        item["severities"].append(severity)
        if pair:
            item["pair_with"].add(pair)

    for entry in entries:
        reason, severity = entry["reason"], entry["severity"]
        if severity not in SEVERITY_RANK:
            findings.append(
                f"sospechosas.csv: fila {entry['line']} con severidad desconocida "
                f"{severity!r}; se trata como baja"
            )
            severity = "baja"
        if reason in GLOBAL_SUSPECT_REASONS:
            key = entry["detail"]
            global_warnings[key] = global_warnings.get(key, 0) + 1
            continue
        if reason == "duplicado_ráfaga":
            leader = _leader(entry["detail"])
            mine, theirs = shape_of(entry["original"]), shape_of(leader)
            if leader and mine and theirs and mine != theirs:
                pair = (
                    PAIR_CUBE_CYLINDER
                    if {mine, theirs} == {"cubo", "cilindro"}
                    else PAIR_OTHER
                )
                text_pair = f"misma toma, {mine} frente a {theirs} ({leader})"
                add(entry["original"], pair, "alta", text_pair, entry, leader)
                add(
                    leader,
                    pair,
                    "alta",
                    f"misma toma, {theirs} frente a {mine} ({entry['original']})",
                    None,
                    entry["original"],
                    entry["session"],  # misma toma ⇒ misma sesión (M0 agrupa por sesión)
                )
                continue
            if leader and theirs is None:
                findings.append(
                    f"sospechosas.csv: fila {entry['line']}: no se conoce la forma "
                    f"del representante {leader}"
                )
        elif reason not in SUSPECT_TIERS:
            findings.append(
                f"sospechosas.csv: fila {entry['line']} con motivo desconocido "
                f"{reason!r}; se coloca al final"
            )
        add(entry["original"], reason, severity, entry["detail"], entry)

    items = []
    for item in queue.values():
        tier = min(SUSPECT_TIERS.get(r, UNKNOWN_TIER) for r in item["reasons"])
        severity = min(item["severities"], key=SEVERITY_RANK.get)
        pair_key = (
            tuple(sorted({item["original"], *item["pair_with"]}))
            if tier in (0, 2)
            else (item["original"],)
        )
        items.append(
            (
                (tier, SEVERITY_RANK[severity], pair_key, item["session"], item["original"]),
                MappingProxyType(
                    {
                        "original": item["original"],
                        "reasons": tuple(item["reasons"]),
                        "details": tuple(item["details"]),
                        "severity": severity,
                        "tier": tier,
                        "pair_with": tuple(sorted(item["pair_with"])),
                        "session": item["session"],
                        "shape": item["shape"],
                        "color": item["color"],
                    }
                ),
            )
        )
    items.sort(key=lambda pair: pair[0])
    warnings = tuple(
        f"forma_confundida_con_sesion: {detail} ({count} "
        f"{'imagen' if count == 1 else 'imágenes'}; aviso global, "
        "no se revisa imagen por imagen: requiere sesiones nuevas)"
        for detail, count in global_warnings.items()
    )
    return MappingProxyType(
        {
            "queue": tuple(i for _, i in items),
            "global_warnings": warnings,
            "findings": tuple(findings),
            "rows": len(entries),
        }
    )
