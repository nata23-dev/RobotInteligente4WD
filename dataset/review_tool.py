"""Escritura de la capa aditiva de correcciones (journaled, atómica, todo o nada).

Única superficie de escritura de la herramienta de revisión:
``metadata/label_corrections.jsonl`` (solo se agregan eventos; el archivo se
reescribe entero con ``commit()`` conservando intactas y en orden todas las
líneas previas), ``metadata/reviews.json`` (mismo formato que
``dataset.tools.set_review``) y la invalidación de ``split_sessions.json``.
Nunca toca ``images/``, ``derived/``, ``manifest.csv`` ni ``vision_v2.jsonl``.
No usa ``DatasetCapture`` ni ``Burst``.

Las simulaciones (``dry_run``) no llaman a ``consistent()``: leen con la vista
sin escritura de ``dataset.labels``.
"""

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import threading
import uuid

from dataset.labels import (
    CORRECTIONS,
    FLAGS,
    NEGATIVE_KINDS,
    REVIEW_STATES,
    TOOL_VERSION,
    flags_problem,
    label_problem,
    resolve,
)
from dataset.storage import commit, consistent, safe_path

DEFAULT_REVIEWER = "operador"
SPLIT_FILE = "metadata/split_sessions.json"
REVIEWS_FILE = "metadata/reviews.json"
SPLIT_REASON_LABELS = "Etiquetas modificadas; regenerar división"
# Misma razón que dataset.tools.set_review para cambios solo de revisión.
SPLIT_REASON_REVIEW = "Revisión modificada; regenerar división"
TEMPLATE_COLUMNS = (
    "original",
    "session",
    "shape_actual",
    "color_actual",
    "new_shape",
    "new_color",
    "negative_kind",
    "flags_set",
    "flags_clear",
    "review",
    "reason",
)
MAX_REASON = 200
MAX_BACKUP_FILE = 64 * 1024 * 1024
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class ReviewError(ValueError):
    """Validación o escritura rechazada; no se escribió nada."""


# ---------------------------------------------------------------------------
# Copia de seguridad de metadatos (una por sesión de uso = proceso)
# ---------------------------------------------------------------------------

_backups = {}
_backup_lock = threading.Lock()


def reset_backup_session():
    """Inicia una nueva "sesión de uso" (la próxima escritura vuelve a respaldar)."""
    with _backup_lock:
        _backups.clear()


def default_backup_dir(root):
    """``<project-root>/.tools/backups`` cuando el dataset es ``<project-root>/dataset``."""
    return Path(root).resolve().parent / ".tools" / "backups"


def _write_backup_file(path, data):
    # "xb": creación exclusiva; jamás sobrescribe una copia previa.
    with Path(path).open("xb") as stream:
        stream.write(data)


def ensure_backup(root, backup_dir=None):
    """Copia ``metadata/*`` (archivos pequeños) antes de la primera escritura.

    Devuelve la carpeta creada. Si falla, lanza ReviewError y no se escribe nada.
    """
    root = Path(root).resolve()
    key = str(root)
    with _backup_lock:
        if key in _backups:
            return _backups[key]
        base = Path(backup_dir).resolve() if backup_dir else default_backup_dir(root)
        if base.is_relative_to(root):
            raise ReviewError("La copia de seguridad no puede guardarse dentro del dataset")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            base.mkdir(parents=True, exist_ok=True)
            folder = None
            for suffix in range(100):
                candidate = base / (
                    f"metadata_{stamp}" + (f"_{suffix}" if suffix else "")
                )
                try:
                    candidate.mkdir()
                except FileExistsError:
                    continue
                folder = candidate
                break
            if folder is None:
                raise OSError("no hay nombre libre para la copia")
            source = root / "metadata"
            copied = []
            if source.is_dir():
                for item in sorted(source.iterdir()):
                    if not item.is_file() or item.suffix == ".tmp":
                        continue
                    if item.stat().st_size > MAX_BACKUP_FILE:
                        continue
                    data = item.read_bytes()
                    _write_backup_file(folder / item.name, data)
                    if (folder / item.name).read_bytes() != data:
                        raise OSError(f"verificación fallida: {item.name}")
                    copied.append(item.name)
            index = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "files": {
                    name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                    for name in copied
                },
                "tool_version": TOOL_VERSION,
            }
            _write_backup_file(
                folder / "_respaldo.json",
                json.dumps(index, ensure_ascii=False, indent=2).encode("utf-8"),
            )
        except OSError as exc:
            raise ReviewError(
                f"No se pudo crear la copia de seguridad de metadatos ({exc}); "
                "no se escribió nada"
            ) from exc
        _backups[key] = folder
        return folder


# ---------------------------------------------------------------------------
# Planificación pura (qué eventos se escribirían)
# ---------------------------------------------------------------------------


def _now():
    return datetime.now(timezone.utc).isoformat()


def _reviewer(value):
    value = (value or DEFAULT_REVIEWER).strip() if isinstance(value, str) else None
    if not value or len(value) > 64 or _CONTROL.search(value):
        raise ReviewError("Revisor: texto de 1–64 caracteres sin controles")
    return value


def _reason(value):
    value = "" if value is None else str(value).strip()
    if len(value) > MAX_REASON or _CONTROL.search(value):
        raise ReviewError(f"Motivo: hasta {MAX_REASON} caracteres sin controles")
    return value


def _event(record, sha, kind, reviewer, group, reason, **fields):
    event = {
        "event_id": uuid.uuid4().hex,
        "utc": _now(),
        "original": record["original"],
        "original_sha256": sha,
        "kind": kind,
        "reviewer": reviewer,
        "tool_version": TOOL_VERSION,
        "group_id": group,
    }
    if reason:
        event["reason"] = reason
    event.update(fields)
    return event


def _check_original(root, records, original):
    if not isinstance(original, str) or not original:
        return "Original vacío"
    try:
        safe_path(root, original)
    except ValueError:
        return f"Ruta fuera del dataset: {original}"
    record = records.get(original)
    if record is None or not record["registered"]:
        return f"Original inexistente o no registrado en el manifiesto: {original}"
    if not record["file_exists"]:
        return f"Original registrado pero el archivo no existe: {original}"
    return None


def plan(root, changes, reviewer=DEFAULT_REVIEWER, resolution=None):
    """Calcula eventos para ``changes`` frente al estado efectivo actual.

    ``changes``: lista de dicts con ``original`` y opcionalmente ``label``
    (shape, color, negative_kind), ``flags_set``, ``flags_clear``, ``review``,
    ``reason``. Lo que ya coincide con el estado efectivo se omite (idempotencia
    por contenido). Devuelve dict con events, reviews, skipped, errors.
    """
    root = Path(root).resolve()
    reviewer = _reviewer(reviewer)
    resolution = resolution or resolve(root)
    records = resolution.by_original()
    group = uuid.uuid4().hex
    events, reviews, skipped, errors, seen = [], {}, [], [], set()
    hashes = {}
    for index, change in enumerate(changes, 1):
        where = change.get("where") or f"cambio {index}"
        original = change.get("original")
        problem = _check_original(root, records, original)
        if problem:
            errors.append(f"{where}: {problem}")
            continue
        if original in seen:
            errors.append(f"{where}: original repetido en el mismo lote: {original}")
            continue
        seen.add(original)
        try:
            reason = _reason(change.get("reason"))
        except ReviewError as exc:
            errors.append(f"{where}: {exc}")
            continue
        record = records[original]
        if original not in hashes:
            hashes[original] = hashlib.sha256(
                safe_path(root, original).read_bytes()
            ).hexdigest()
        sha = hashes[original]
        produced = 0
        label = change.get("label")
        if label is not None:
            shape, color, negative = label
            negative = negative or None
            problem = label_problem(shape, color, negative)
            if problem:
                errors.append(f"{where}: {problem}")
                continue
            current = (record["shape"], record["color"], record["negative_kind"])
            if (shape, color, negative) != current:
                fields = {"shape": shape, "color": color}
                if shape == "no_objetivo":
                    fields["negative_kind"] = negative
                fields["from"] = {
                    "shape": current[0],
                    "color": current[1],
                    "negative_kind": current[2],
                }
                events.append(
                    _event(record, sha, "label", reviewer, group, reason, **fields)
                )
                produced += 1
        add = list(change.get("flags_set") or ())
        remove = list(change.get("flags_clear") or ())
        problem = flags_problem(add) or flags_problem(remove)
        if not problem and set(add) & set(remove):
            problem = "una marca no puede activarse y desactivarse a la vez"
        if problem:
            errors.append(f"{where}: {problem}")
            continue
        current_flags = set(record["flags"])
        add = [f for f in FLAGS if f in add and f not in current_flags]
        remove = [f for f in FLAGS if f in remove and f in current_flags]
        if add or remove:
            events.append(
                _event(
                    record, sha, "flags", reviewer, group, reason, set=add, clear=remove
                )
            )
            produced += 1
        state = change.get("review")
        if state:
            if state not in REVIEW_STATES:
                errors.append(
                    f"{where}: estado de revisión inválido: {state!r} "
                    f"(válidos: {', '.join(REVIEW_STATES)})"
                )
                continue
            if state != record["review_state"]:
                events.append(
                    _event(
                        record,
                        sha,
                        "review",
                        reviewer,
                        group,
                        reason,
                        state=state,
                        **{"from": record["review_state"]},
                    )
                )
                reviews[original] = state
                produced += 1
        if not produced:
            skipped.append(original)
    return {
        "events": events,
        "reviews": reviews,
        "skipped": skipped,
        "errors": errors,
        "group_id": group,
        "findings": list(resolution.findings),
    }


# ---------------------------------------------------------------------------
# Escritura
# ---------------------------------------------------------------------------


def _payload(root, events, reviews):
    path = root / CORRECTIONS
    previous = path.read_bytes() if path.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"  # una línea final truncada queda aislada, sin editarla
    lines = b"".join(
        (json.dumps(e, ensure_ascii=False) + "\n").encode("utf-8") for e in events
    )
    files = {CORRECTIONS: previous + lines}
    if reviews:
        decisions_path = root / REVIEWS_FILE
        try:
            decisions = (
                json.loads(decisions_path.read_text(encoding="utf-8"))
                if decisions_path.exists()
                else {}
            )
            if not isinstance(decisions, dict):
                raise ValueError
        except ValueError as exc:
            raise ReviewError("reviews.json ilegible; no se modificó nada") from exc
        for original, state in reviews.items():
            decisions[original] = {"state": state, "updated_utc": _now()}
        files[REVIEWS_FILE] = json.dumps(
            decisions, ensure_ascii=False, indent=2
        ).encode("utf-8")
    if (root / SPLIT_FILE).exists():
        only_review = all(e["kind"] == "review" for e in events)
        files[SPLIT_FILE] = json.dumps(
            {
                "valid": False,
                "reason": SPLIT_REASON_REVIEW if only_review else SPLIT_REASON_LABELS,
            }
        ).encode("utf-8")
    return files


def _write(root, events, reviews, backup_dir, guard):
    guard()  # p. ej., captura iniciada: abortar antes incluso de respaldar
    ensure_backup(root, backup_dir)
    files = _payload(root, events, reviews)
    guard()
    commit(root, files, guard)


def _run(root, build, dry_run, backup_dir, guard):
    """Planifica con ``build(resolution)`` y escribe todo o nada."""
    root = Path(root).resolve()
    guard = guard or (lambda: None)
    if dry_run:
        result = build(resolve(root))
        result["applied"] = False
        return result
    with consistent(root):
        result = build(resolve(root))
        if result["errors"]:
            raise ReviewError("\n".join(result["errors"]))
        if result["events"]:
            _write(root, result["events"], result["reviews"], backup_dir, guard)
        result["applied"] = bool(result["events"])
        return result


def apply_changes(
    root,
    changes,
    reviewer=DEFAULT_REVIEWER,
    dry_run=False,
    backup_dir=None,
    guard=None,
):
    """Aplica una lista de cambios en una sola transacción (todo o nada)."""
    return _run(
        root,
        lambda res: plan(root, changes, reviewer, res),
        dry_run,
        backup_dir,
        guard,
    )


def apply_label(
    root,
    original,
    shape,
    color,
    negative_kind=None,
    reason="",
    reviewer=DEFAULT_REVIEWER,
    backup_dir=None,
    guard=None,
):
    return apply_changes(
        root,
        [dict(original=original, label=(shape, color, negative_kind), reason=reason)],
        reviewer,
        backup_dir=backup_dir,
        guard=guard,
    )


def set_flags(
    root,
    original,
    flags_set=(),
    flags_clear=(),
    reason="",
    reviewer=DEFAULT_REVIEWER,
    backup_dir=None,
    guard=None,
):
    return apply_changes(
        root,
        [
            dict(
                original=original,
                flags_set=flags_set,
                flags_clear=flags_clear,
                reason=reason,
            )
        ],
        reviewer,
        backup_dir=backup_dir,
        guard=guard,
    )


def set_review_state(
    root,
    original,
    state,
    reason="",
    reviewer=DEFAULT_REVIEWER,
    backup_dir=None,
    guard=None,
):
    """Registra el evento y refleja el estado en reviews.json en la MISMA transacción."""
    return apply_changes(
        root,
        [dict(original=original, review=state, reason=reason)],
        reviewer,
        backup_dir=backup_dir,
        guard=guard,
    )


def _event_review(events, original):
    """Estado de revisión que dictan los eventos (o el previo a la herramienta)."""
    mine = [e for e in events if e["original"] == original and e["kind"] == "review"]
    applied = [e for e in mine if e["status"] == "aplicado"]
    if applied:
        return applied[-1]["state"]
    return mine[0].get("from") if mine else None


def _plan_revert(root, resolution, targets, reviewer, reason):
    reviewer = _reviewer(reviewer)
    reason = _reason(reason)
    by_id = {e["event_id"]: e for e in resolution.events}
    records = resolution.by_original()
    group = uuid.uuid4().hex
    events, errors = [], []
    for identity in targets:
        target = by_id.get(identity)
        if target is None:
            errors.append(f"Evento inexistente: {identity}")
            continue
        if target["status"] == "revertido":
            errors.append(f"El evento {identity} ya está revertido")
            continue
        if target["status"] == "desfasado":
            errors.append(f"El evento {identity} está desfasado (imagen cambiada)")
            continue
        problem = _check_original(root, records, target["original"])
        if problem:
            errors.append(problem)
            continue
        events.append(
            _event(
                records[target["original"]],
                target["original_sha256"],
                "revert",
                reviewer,
                group,
                reason,
                target_event_id=identity,
                target_kind=target["kind"],
            )
        )
    reviews = {}
    if events and not errors:
        # Simular el resultado para sincronizar reviews.json con los eventos.
        simulated = resolve(root, pending_events=events)
        current = resolution.by_original()
        touched = {by_id[e["target_event_id"]]["original"] for e in events}
        for original in touched:
            state = _event_review(simulated.events, original)
            if state and state != current[original]["review_state"]:
                reviews[original] = state
    return {
        "events": events,
        "reviews": reviews,
        "skipped": [],
        "errors": errors,
        "group_id": group,
        "findings": list(resolution.findings),
    }


def revert(
    root,
    event_id,
    reason="",
    reviewer=DEFAULT_REVIEWER,
    dry_run=False,
    backup_dir=None,
    guard=None,
):
    """Deshace un evento escribiendo otro (``kind: revert``)."""
    return revert_events(root, [event_id], reason, reviewer, dry_run, backup_dir, guard)


def revert_events(
    root,
    event_ids,
    reason="",
    reviewer=DEFAULT_REVIEWER,
    dry_run=False,
    backup_dir=None,
    guard=None,
):
    return _run(
        root,
        lambda res: _plan_revert(root, res, list(event_ids), reviewer, reason),
        dry_run,
        backup_dir,
        guard,
    )


def last_change(resolution, original=None, group_id=None):
    """Eventos aplicados (no revert) del último cambio: un grupo completo."""
    candidates = [
        e
        for e in resolution.events
        if e["status"] == "aplicado"
        and e["kind"] != "revert"
        and (original is None or e["original"] == original)
        and (group_id is None or e.get("group_id") == group_id)
    ]
    if not candidates:
        return []
    group = candidates[-1].get("group_id")
    return [e["event_id"] for e in candidates if e.get("group_id") == group]


def undo_last(
    root,
    original=None,
    group_id=None,
    reviewer=DEFAULT_REVIEWER,
    backup_dir=None,
    guard=None,
):
    """Revierte el último cambio (de un original, de un grupo o global)."""

    def build(resolution):
        targets = last_change(resolution, original, group_id)
        if not targets:
            return {
                "events": [],
                "reviews": {},
                "skipped": [],
                "errors": ["No hay cambios que deshacer"],
                "group_id": None,
                "findings": [],
            }
        return _plan_revert(root, resolution, targets, reviewer, "deshacer")

    return _run(root, build, False, backup_dir, guard)


# ---------------------------------------------------------------------------
# Plantilla CSV por lotes
# ---------------------------------------------------------------------------


def template_rows(resolution, originals=None, session=None, reasons=None):
    """Filas de plantilla (solo lectura). ``originals`` fija orden y selección."""
    records = resolution.by_original()
    names = list(originals) if originals is not None else list(records)
    rows = []
    for name in names:
        record = records.get(name)
        if record is None or (session and record["session"] != session):
            continue
        rows.append(
            {
                "original": name,
                "session": record["session"] or "",
                "shape_actual": record["shape"] or "",
                "color_actual": record["color"] or "",
                "new_shape": "",
                "new_color": "",
                "negative_kind": "",
                "flags_set": "",
                "flags_clear": "",
                "review": "",
                "reason": (reasons or {}).get(name, ""),
            }
        )
    return rows


def render_template(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=TEMPLATE_COLUMNS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def parse_template(data):
    """Lee una plantilla (BOM y CRLF tolerados). Encabezado exacto o error."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ReviewError("La plantilla no es UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = tuple((c or "").strip() for c in (reader.fieldnames or ()))
    if header != TEMPLATE_COLUMNS:
        raise ReviewError(
            "Encabezado de plantilla inesperado. Se esperaba: "
            + ",".join(TEMPLATE_COLUMNS)
            + " · se encontró: "
            + ",".join(header)
        )
    rows = []
    for number, row in enumerate(reader, 2):
        if None in row:
            raise ReviewError(f"Fila {number}: más columnas que el encabezado")
        clean = {k.strip(): (v or "").strip() for k, v in row.items()}
        if not any(clean.values()):
            continue
        clean["line"] = number
        rows.append(clean)
    return rows


def _flag_list(text):
    return [f for f in re.split(r"[;|,\s]+", text or "") if f]


def template_changes(rows, resolution):
    """Convierte filas de plantilla en cambios; devuelve (cambios, avisos)."""
    records = resolution.by_original()
    changes, warnings = [], []
    for row in rows:
        where = f"fila {row['line']}"
        original = row["original"]
        record = records.get(original)
        change = {"original": original, "where": where, "reason": row["reason"]}
        if record is not None:
            for column, field in (("shape_actual", "shape"), ("color_actual", "color")):
                if row[column] and row[column] != (record[field] or ""):
                    warnings.append(
                        f"{where}: plantilla desactualizada para {original} "
                        f"({column}={row[column]}, efectivo={record[field]})"
                    )
        if row["new_shape"] or row["new_color"] or row["negative_kind"]:
            current_shape = record["shape"] if record else None
            current_color = record["color"] if record else None
            shape = row["new_shape"] or current_shape
            color = row["new_color"] or current_color
            negative = row["negative_kind"] or None
            if (
                shape == "no_objetivo"
                and negative is None
                and record
                and record["shape"] == "no_objetivo"
                and record["negative_kind"] in NEGATIVE_KINDS
            ):
                negative = record["negative_kind"]
            change["label"] = (shape, color, negative)
        change["flags_set"] = _flag_list(row["flags_set"])
        change["flags_clear"] = _flag_list(row["flags_clear"])
        change["review"] = row["review"] or None
        changes.append(change)
    return changes, warnings


def apply_batch(
    root,
    rows,
    dry_run=True,
    reviewer=DEFAULT_REVIEWER,
    backup_dir=None,
    guard=None,
):
    """Aplica filas de plantilla: valida TODO antes de escribir; por defecto simula."""

    def build(resolution):
        changes, warnings = template_changes(rows, resolution)
        result = plan(root, changes, reviewer, resolution)
        result["warnings"] = warnings
        return result

    result = _run(root, build, dry_run, backup_dir, guard)
    return result
