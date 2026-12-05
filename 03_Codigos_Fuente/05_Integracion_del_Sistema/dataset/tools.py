"""Revisión persistente y división reproducible por sesiones o por bloques de
tiempo, siempre sin separar duplicados."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import cv2
from dataset.storage import consistent, safe_path, commit

STATES = ("sin_revisar", "aceptada", "rechazada")
# Por debajo de este número de negativos en validation o test, split_sessions
# añade un aviso informativo (no bloquea training_ready).
MIN_EVAL_NEGATIVES = 10
# Con negativos presentes, train necesita al menos este número de no_objetivo;
# si no, training_ready=False (bloqueante).
MIN_TRAIN_NEGATIVES = 10

# --- Modo "bloques" (M0d) ---------------------------------------------------
# Fotos consecutivas (misma sesión, forma y color, por captured_utc) por bloque.
BLOQUE_FOTOS = 8
# Un último bloque con menos fotos que esto se une al anterior.
BLOQUE_MIN_FOTOS = 4
# Fotos excluidas a cada lado de una frontera temporal entre subconjuntos.
MARGEN_FOTOS = 2
# Dos fotos consecutivas del mismo flujo separadas <= esta ventana (s) son la
# misma ráfaga y sus bloques se unen. Burst dispara cada 1 s por defecto y un
# reposicionamiento manual suele tardar más. Heurística NO calibrada con el
# dataset real: ajustable con ``burst_window_s``.
RAFAGA_VENTANA_S = 1.5
# Fracción aproximada (en fotos) de validation dentro de cada clase no reservada.
FRACCION_VALIDACION = 0.20
# Avisos informativos de positivos por color (no bloquean).
MIN_COLOR_EVAL = 10
MIN_COLOR_TRAIN = 30
BLOCKS_SCHEMA_VERSION = 3
POSITIVE_SHAPES = ("cubo", "cilindro", "prisma_triangular")
POSITIVE_COLORS = ("rojo", "verde", "azul")
SUBSETS = ("train", "validation", "test")
BLOCK_SCOPE = (
    "Alcance del modo bloques: valida DENTRO de la misma configuración (misma luz "
    "y mismas figuras); la única prueba independiente es la sesión reservada para "
    "test. No prueba robustez ante luz distinta."
)
NO_RESERVED_TEST = (
    "Sin sesión independiente de prueba: ninguna sesión contiene positivos de las "
    "3 formas y de los 3 colores (indique reserved_test o capture una sesión "
    "mixta); división NO habilitada para entrenamiento"
)


def originals(root):
    root = Path(root).resolve()
    with consistent(root):
        path = root / "metadata/manifest.csv"
        if not path.exists():
            return []
        found = {}
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    p = safe_path(root, row.get("image", ""))
                except ValueError:
                    continue
                if row.get("source") == "camara_real" and p.is_file():
                    found.setdefault(row["image"], row)
        return list(found.values())


def review(root):
    root = Path(root)
    with consistent(root):
        path = root / "metadata/vision_v2.jsonl"
        records = (
            {
                r["original"]: r
                for r in (
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            }
            if path.exists()
            else {}
        )
        decisions = root / "metadata/reviews.json"
        states = (
            json.loads(decisions.read_text(encoding="utf-8"))
            if decisions.exists()
            else {}
        )
        manifest = root / "metadata/manifest.csv"
        if manifest.exists():
            with manifest.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("source") != "camara_real":
                        continue
                    try:
                        safe_path(root, row["image"])
                    except ValueError:
                        continue
                    records.setdefault(
                        row["image"],
                        dict(
                            row,
                            original=row["image"],
                            id=Path(row["image"]).stem,
                            quality={
                                "warnings": ["Original anterior sin evaluación v2"]
                            },
                            crop=None,
                            roi=None,
                        ),
                    )
        for name, r in records.items():
            r["file_exists"] = safe_path(root, name).is_file()
            r["review"] = states.get(name, {}).get(
                "state", r.get("review", "sin_revisar")
            )
        return list(records.values())


def set_review(root, original, state):
    if state not in STATES:
        raise ValueError("Revisión: sin_revisar, aceptada o rechazada")
    root = Path(root)
    with consistent(root):
        records = {r["original"]: r for r in review(root)}
        if original not in records or not safe_path(root, original).is_file():
            raise ValueError("Original inexistente o no registrado")
        path = root / "metadata/reviews.json"
        decisions = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        from datetime import datetime, timezone

        decisions[original] = {
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        files = {
            "metadata/reviews.json": json.dumps(
                decisions, ensure_ascii=False, indent=2
            ).encode("utf-8")
        }
        if (root / "metadata/split_sessions.json").exists():
            files["metadata/split_sessions.json"] = json.dumps(
                {"valid": False, "reason": "Revisión modificada; regenerar división"}
            ).encode("utf-8")
        commit(root, files)


def image_digest(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    return hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()


def _scan_images(root, rows, reviews, linked, link, warnings):
    """Huellas de originales, recortes y derivados normalizados.

    Comprueba integridad (archivos presentes y decodificables, original sin
    modificar tras normalizar) y llama ``link(row, previous)`` cada vez que una
    huella de píxeles ya vista reaparece con etiquetas compatibles (duplicado
    exacto). Añade a ``warnings`` los legados no decodificables. Devuelve
    ``{original: recorte}`` y deja ``row["sha256"]`` en cada fila. Compartido
    por los modos "sesiones" y "bloques" (mismo criterio de duplicados).
    """
    hashes, derived = {}, {}
    for row in rows:
        name = row["image"]
        record = reviews[name]
        digest = image_digest(safe_path(root, name))
        row["sha256"] = digest
        if digest:
            if digest in hashes:
                previous = hashes[digest]
                if (
                    previous["shape"] != row["shape"]
                    or previous["color"] != row["color"]
                ):
                    raise ValueError(
                        "Duplicado exacto con etiquetas humanas incompatibles; revisar antes de dividir"
                    )
                link(row, previous)
            else:
                hashes[digest] = row
        elif record["review"] == "aceptada":
            raise ValueError("Imagen aceptada no decodificable; revisar archivo")
        else:
            warnings.append(
                "Archivo legado sin revisar no decodificable: "
                + name
                + "; división solo de planificación, no apta para entrenar"
            )
        cp = record.get("crop")
        if cp and not safe_path(root, cp).is_file():
            raise ValueError("Falta archivo derivado: " + cp)
        if cp:
            crop_digest = image_digest(safe_path(root, cp))
            if crop_digest is None:
                raise ValueError("Recorte no decodificable: " + cp)
            if crop_digest in hashes:
                previous = hashes[crop_digest]
                if (
                    previous["shape"] != row["shape"]
                    or previous["color"] != row["color"]
                ):
                    raise ValueError(
                        "Recorte duplicado con etiquetas incompatibles"
                    )
                link(row, previous)
            else:
                hashes[crop_digest] = row
        for item in linked.get(name, []):
            if (
                hashlib.sha256(safe_path(root, name).read_bytes()).hexdigest()
                != item["original_sha256"]
            ):
                raise ValueError(
                    "Original modificado después de normalizar: " + name
                )
            for relative in (item["normalized"], item.get("crop")):
                if not relative:
                    continue
                if not safe_path(root, relative).is_file():
                    raise ValueError("Falta derivado normalizado: " + relative)
                dg = image_digest(safe_path(root, relative))
                if dg is None:
                    raise ValueError("Derivado no decodificable: " + relative)
                if dg in hashes:
                    previous = hashes[dg]
                    if (
                        previous["shape"] != row["shape"]
                        or previous["color"] != row["color"]
                    ):
                        raise ValueError("Derivado con etiquetas incompatibles")
                    link(row, previous)
                else:
                    hashes[dg] = row
        derived[name] = cp
    return derived


def split_sessions(
    root, seed=42, mode="sesiones", reserved_test=None, burst_window_s=None
):
    """Divide el dataset en train/validation/test y escribe split_sessions.json.

    ``mode="sesiones"`` (por defecto de la función, comportamiento histórico y
    byte a byte idéntico): sesiones completas unidas por duplicados.
    ``mode="bloques"``: bloques de tiempo con cobertura de color y sesión de
    prueba reservada (ver ``_split_blocks``). ``reserved_test`` y
    ``burst_window_s`` solo se aceptan en modo "bloques".
    """
    if mode == "bloques":
        return _split_blocks(root, seed, reserved_test, burst_window_s)
    if mode != "sesiones":
        raise ValueError('Modo de división desconocido: use "sesiones" o "bloques"')
    if reserved_test is not None or burst_window_s is not None:
        raise ValueError(
            'reserved_test y burst_window_s solo se aceptan en modo "bloques"'
        )
    root = Path(root)
    with consistent(root):
        reviews = {r["original"]: r for r in review(root)}
        manifest = root / "metadata/manifest.csv"
        if manifest.exists():
            with manifest.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if (
                        row.get("source") == "camara_real"
                        and reviews.get(row["image"], {}).get("review") != "rechazada"
                        and not safe_path(root, row["image"]).is_file()
                    ):
                        raise ValueError("Falta original registrado: " + row["image"])
        rows = [
            r for r in originals(root) if reviews[r["image"]]["review"] != "rechazada"
        ]
        # M0b: con capa de correcciones, forma/color salen de effective_records.
        corrections = root / "metadata/label_corrections.jsonl"
        corrections_digest = None
        if corrections.exists():
            from dataset.labels import resolve

            resolution = resolve(root)
            corrections_digest = resolution.corrections_digest
            effective = resolution.by_original()
            for r in rows:
                if r["image"] in effective:
                    r["shape"] = effective[r["image"]]["shape"]
                    r["color"] = effective[r["image"]]["color"]
        sessions = sorted({r["session"] for r in rows})
        if len(sessions) < 3:
            raise ValueError(
                "Se requieren al menos tres sesiones reales independientes; no se dividirán ráfagas"
            )
        parent = {s: s for s in sessions}

        def find(s):
            while parent[s] != s:
                s = parent[s]
            return s

        from dataset.normalize import records as normalized_records

        linked = {}
        for item in normalized_records(root):
            if item.get("review") == "rechazada":
                continue
            linked.setdefault(item["original"], []).append(item)
        warnings = [
            "Porcentajes aproximados por grupos completos; revisar balance y diversidad."
        ]

        def link(row, previous):
            parent[find(row["session"])] = find(previous["session"])

        derived = _scan_images(root, rows, reviews, linked, link, warnings)
        groups = {}
        for s in sessions:
            groups.setdefault(find(s), []).append(s)
        groups = list(groups.values())
        if len(groups) < 3:
            raise ValueError(
                "Duplicados enlazan sesiones: faltan tres grupos independientes para evitar fuga"
            )
        # Precálculo por sesión: formas presentes y número de negativos
        # (no_objetivo). Mismo criterio que la comprobación de cobertura final:
        # cuentan todas las filas no rechazadas.
        shapes_by_session, negatives_by_session = {}, {}
        for r in rows:
            shapes_by_session.setdefault(r["session"], set()).add(r["shape"])
            if r["shape"] == "no_objetivo":
                negatives_by_session[r["session"]] = (
                    negatives_by_session.get(r["session"], 0) + 1
                )
        # Solo se buscan negativos en los tres conjuntos si es posible: al menos
        # tres grupos independientes con algún negativo. Si no, el bucle se
        # comporta exactamente como antes (primer candidato con las tres formas).
        seek_negatives = (
            sum(any(negatives_by_session.get(s) for s in g) for g in groups)
            >= 3
        )
        rng = random.Random(seed)
        assignment = None  # primer candidato válido para las formas positivas
        best, best_score = None, None  # mejor candidato con negativos en los tres
        for _ in range(512):
            candidate = [list(g) for g in groups]
            rng.shuffle(candidate)
            ntest = max(1, round(len(candidate) * 0.15))
            nval = max(1, round(len(candidate) * 0.15))
            split = {
                s: (
                    "test"
                    if i < ntest
                    else "validation" if i < ntest + nval else "train"
                )
                for i, g in enumerate(candidate)
                for s in g
            }
            if not all(
                {"cubo", "cilindro", "prisma_triangular"}
                <= set().union(
                    *(shapes_by_session[s] for s, v in split.items() if v == subset)
                )
                for subset in ("train", "validation", "test")
            ):
                continue
            if assignment is None:
                assignment = split
            if not seek_negatives:
                break
            negatives = {
                subset: sum(
                    negatives_by_session.get(s, 0)
                    for s, v in split.items()
                    if v == subset
                )
                for subset in ("train", "validation", "test")
            }
            if min(negatives.values()) < 1:
                continue
            # Criterio lexicográfico: 1) maximizar el mínimo de negativos entre
            # los TRES conjuntos (evita dejar train casi sin negativos);
            # 2) maximizar min(validation, test); 3) desempate determinista:
            # gana el primero en el orden de barajado (solo semilla y datos).
            score = (
                min(negatives.values()),
                min(negatives["validation"], negatives["test"]),
            )
            if best_score is None or score > best_score:
                best, best_score = split, score
        if best is not None:
            assignment = best
        if assignment is None:
            raise ValueError(
                "No se encontró división de sesiones/duplicados con las tres clases en cada conjunto"
            )
        items = [
            dict(
                original=r["image"],
                derived=derived[r["image"]],
                normalizations=linked.get(r["image"], []),
                session=r["session"],
                shape=r["shape"],
                color=r["color"],
                subset=assignment[r["session"]],
                sha256=r["sha256"],
                review=reviews[r["image"]]["review"],
                eligible_for_training=reviews[r["image"]]["review"] == "aceptada"
                and r["sha256"] is not None,
            )
            for r in rows
        ]
        summary = {}
        for subset in ("train", "validation", "test"):
            selected = [r for r in items if r["subset"] == subset]
            summary[subset] = {
                "total": len(selected),
                "shapes": {
                    k: sum(r["shape"] == k for r in selected)
                    for k in ("cubo", "cilindro", "prisma_triangular", "no_objetivo")
                },
                "colors": {
                    k: sum(r["color"] == k for r in selected)
                    for k in ("rojo", "verde", "azul", "sin_color")
                },
            }
        # Cada causa de training_ready=False tiene su propia advertencia.
        not_eligible = any(not r["eligible_for_training"] for r in items)
        ready = not not_eligible
        negatives = {
            subset: summary[subset]["shapes"]["no_objetivo"]
            for subset in ("train", "validation", "test")
        }
        if any(negatives.values()):
            if min(negatives.values()) < 1:
                ready = False
                warnings.append(
                    "Negativos sin cobertura en los tres conjuntos; ampliar sesiones independientes"
                )
            if 0 < negatives["train"] < MIN_TRAIN_NEGATIVES:
                # Bloqueante (train = 0 ya lo cubre la advertencia de cobertura).
                ready = False
                warnings.append(
                    f"Pocos negativos en entrenamiento (train={negatives['train']}; "
                    f"se requieren >= {MIN_TRAIN_NEGATIVES}): ampliar sesiones con "
                    "no_objetivo; división NO habilitada para entrenamiento"
                )
            if (
                min(negatives.values()) >= 1
                and min(negatives["validation"], negatives["test"])
                < MIN_EVAL_NEGATIVES
            ):
                # Informativa: no modifica training_ready.
                warnings.append(
                    f"Pocos negativos para evaluar (validation={negatives['validation']}, "
                    f"test={negatives['test']}; se recomiendan >= {MIN_EVAL_NEGATIVES}): "
                    "métricas de no_objetivo poco fiables. Aviso informativo, no bloquea"
                )
        if any(
            item.get("review") != "aceptada"
            for group in linked.values()
            for item in group
        ):
            ready = False
            warnings.append(
                "Nuevas normalizaciones pendientes de revisión individual; no habilitadas para entrenamiento"
            )
        if not_eligible:
            # Solo si hay originales realmente no aceptados o no decodificables
            # (los rechazados ya no están en items). Texto sin cambios.
            warnings.append(
                "Hay muestras sin revisar: esta división NO está habilitada para entrenamiento"
            )
        result = {
            "schema_version": 2,
            "valid": True,
            "training_ready": ready,
            "seed": seed,
            "ratios_proposed": [0.70, 0.15, 0.15],
            "sessions": assignment,
            "items": items,
            "summary": summary,
            "warnings": warnings,
        }
        if corrections_digest is not None:
            result["corrections_digest"] = corrections_digest
        commit(
            root,
            {
                "metadata/split_sessions.json": json.dumps(
                    result, ensure_ascii=False, indent=2
                ).encode("utf-8")
            },
        )
        return result


# ---------------------------------------------------------------------------
# Modo "bloques" (M0d): bloques de tiempo con cobertura de color
# ---------------------------------------------------------------------------


def _parse_utc(text):
    """Marca de tiempo (s) de un captured_utc ISO; sin zona se asume UTC."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _pick_validation(groups, sizes):
    """Grupos de una clase que van a validation (~FRACCION_VALIDACION en fotos).

    ``groups`` ya viene barajado con la semilla. Con >= 2 grupos siempre hay al
    menos uno en validation y al menos uno en train. El primero elegido es el
    primero (en orden barajado) que cabe en el objetivo; si ninguno cabe, el
    más pequeño. Después se añaden grupos mientras no se supere el objetivo.
    """
    if len(groups) < 2:
        return set()
    target = FRACCION_VALIDACION * sum(sizes[g] for g in groups)
    first = next((g for g in groups if sizes[g] <= target), None)
    if first is None:
        first = min(groups, key=lambda g: (sizes[g], groups.index(g)))
    chosen, total = [first], sizes[first]
    for g in groups:
        if g in chosen or len(chosen) >= len(groups) - 1:
            continue
        if total + sizes[g] <= target:
            chosen.append(g)
            total += sizes[g]
    return set(chosen)


def _split_blocks(root, seed, reserved_test, burst_window_s):
    """División por bloques de tiempo (``split_sessions(mode="bloques")``).

    1. Registros efectivos (``dataset.labels``): solo camara_real registrados
       en el manifiesto y no rechazados (misma población que el modo sesiones).
    2. Por (sesión, forma, color), orden por captured_utc y cortes de
       BLOQUE_FOTOS fotos; un último bloque < BLOQUE_MIN_FOTOS se une al previo.
    3. Union-find: se unen los bloques con duplicados exactos (original, recorte
       o normalizado; mismo criterio que el modo sesiones) y con fotos
       consecutivas de la misma ráfaga (<= ventana). Grupo = unidad indivisible.
    4. Todo grupo que toque una sesión reservada va a test. El resto se reparte
       train/validation estratificado por clase (forma+color; negativos por su
       color) con semilla fija.
    5. Se excluyen MARGEN_FOTOS a cada lado de cada frontera temporal entre
       subconjuntos distintos del mismo flujo (lista ``excluded_margin``).

    Escribe ``metadata/split_sessions.json`` con ``schema_version`` 3 y
    ``sessions`` vacío: la asignación es por foto (``items[].subset``), así que
    un lector del esquema 2 que asigne por sesión no encuentra sus sesiones y
    rechaza la división en lugar de mezclar subconjuntos (falla seguro).
    """
    from dataset.labels import resolve
    from dataset.normalize import records as normalized_records

    root = Path(root)
    window = RAFAGA_VENTANA_S if burst_window_s is None else float(burst_window_s)
    if not window >= 0:
        raise ValueError("burst_window_s debe ser >= 0")
    if isinstance(reserved_test, str):
        reserved_test = [reserved_test]
    with consistent(root):
        reviews = {r["original"]: r for r in review(root)}
        resolution = resolve(root)
        rows = []
        for record in resolution.records:
            name = record["original"]
            if record["source"] != "camara_real" or not record["registered"]:
                continue
            if reviews.get(name, {}).get("review") == "rechazada":
                continue
            if not safe_path(root, name).is_file():
                raise ValueError("Falta original registrado: " + name)
            if not isinstance(record["session"], str) or not record["session"]:
                raise ValueError("Original sin sesión: " + name)
            rows.append(
                {
                    "image": name,
                    "session": record["session"],
                    "shape": record["shape"],
                    "color": record["color"],
                    "captured_utc": record["captured_utc"],
                    "t": _parse_utc(record["captured_utc"]),
                }
            )
        if not rows:
            raise ValueError("No hay originales reales no rechazados que dividir")
        rows.sort(key=lambda r: r["image"])
        index = {r["image"]: i for i, r in enumerate(rows)}
        parent = list(range(len(rows)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[max(a, b)] = min(a, b)

        linked = {}
        for item in normalized_records(root):
            if item.get("review") == "rechazada":
                continue
            linked.setdefault(item["original"], []).append(item)
        warnings = [BLOCK_SCOPE]
        edges = []  # (foto_a, foto_b, motivo) que pueden unir bloques distintos

        def link(row, previous):
            edges.append((index[row["image"]], index[previous["image"]], "duplicado"))

        derived = _scan_images(root, rows, reviews, linked, link, warnings)

        # --- Flujos (sesión, forma, color) en orden temporal y bloques ---
        streams = {}
        for i, r in enumerate(rows):
            streams.setdefault((r["session"], r["shape"], r["color"]), []).append(i)
        block_of, blocks = {}, {}
        for key in sorted(streams):
            members = sorted(
                streams[key],
                key=lambda i: (
                    rows[i]["t"] is None,
                    rows[i]["t"] or 0.0,
                    rows[i]["image"],
                ),
            )
            streams[key] = members
            chunks = [
                members[k : k + BLOQUE_FOTOS]
                for k in range(0, len(members), BLOQUE_FOTOS)
            ]
            if len(chunks) > 1 and len(chunks[-1]) < BLOQUE_MIN_FOTOS:
                chunks[-2].extend(chunks.pop())
            for n, chunk in enumerate(chunks):
                block_id = f"{key[0]}|{key[1]}|{key[2]}|b{n:03d}"
                blocks[block_id] = chunk
                for i in chunk:
                    block_of[i] = block_id
                    union(chunk[0], i)
            for a, b in zip(members, members[1:]):
                ta, tb = rows[a]["t"], rows[b]["t"]
                if ta is not None and tb is not None and tb - ta <= window:
                    edges.append((a, b, "rafaga"))
        for a, b, _ in edges:
            union(a, b)

        # --- Grupos indivisibles (orden determinista por su primer bloque) ---
        members_of = {}
        for i in range(len(rows)):
            members_of.setdefault(find(i), []).append(i)
        group_blocks = {
            g: sorted({block_of[i] for i in members})
            for g, members in members_of.items()
        }
        order = sorted(members_of, key=lambda g: group_blocks[g][0])
        group_id = {g: f"g{n:04d}" for n, g in enumerate(order)}
        label_of = {}
        for g in order:
            labels = {(rows[i]["shape"], rows[i]["color"]) for i in members_of[g]}
            if len(labels) != 1:  # no debería ocurrir: los enlaces exigen la misma etiqueta
                raise ValueError("Grupo con etiquetas mezcladas; revisar duplicados")
            label_of[g] = labels.pop()
        linked_by = {g: set() for g in order}
        for a, b, kind in edges:
            if block_of[a] != block_of[b]:
                linked_by[find(a)].add(kind)

        # --- Sesión reservada para prueba ---
        sessions = sorted({r["session"] for r in rows})
        auto = reserved_test is None
        if auto:
            # La más reciente con positivos de las 3 formas y de los 3 colores.
            candidates = []
            for session in sessions:
                mine = [r for r in rows if r["session"] == session]
                positives = [
                    r
                    for r in mine
                    if r["shape"] in POSITIVE_SHAPES and r["color"] in POSITIVE_COLORS
                ]
                if {r["shape"] for r in positives} >= set(POSITIVE_SHAPES) and {
                    r["color"] for r in positives
                } >= set(POSITIVE_COLORS):
                    times = [r["t"] for r in mine if r["t"] is not None]
                    candidates.append((bool(times), max(times, default=0.0), session))
            reserved = [max(candidates)[2]] if candidates else []
        else:
            reserved = sorted(set(reserved_test))
            unknown = [s for s in reserved if s not in sessions]
            if unknown:
                raise ValueError(
                    "Sesión reservada sin originales válidos: " + ", ".join(unknown)
                )

        # --- Asignación por grupos ---
        subset_of = {}
        pulled = 0
        for g in order:
            if any(rows[i]["session"] in reserved for i in members_of[g]):
                subset_of[g] = "test"
                pulled += sum(rows[i]["session"] not in reserved for i in members_of[g])
        classes = {}
        for g in order:
            if g not in subset_of:
                classes.setdefault(label_of[g], []).append(g)
        sizes = {g: len(members_of[g]) for g in order}
        rng = random.Random(seed)
        for cls in sorted(classes):
            shuffled = list(classes[cls])
            rng.shuffle(shuffled)
            validation = _pick_validation(shuffled, sizes)
            for g in shuffled:
                subset_of[g] = "validation" if g in validation else "train"
        subset = {i: subset_of[find(i)] for i in range(len(rows))}

        # --- Margen temporal en cada frontera entre subconjuntos distintos ---
        excluded, frontiers = {}, 0
        for key in sorted(streams):
            members = streams[key]
            for pos in range(len(members) - 1):
                a, b = members[pos], members[pos + 1]
                if subset[a] == subset[b]:
                    continue
                frontiers += 1
                frontier = f"{subset[a]}|{subset[b]}"
                side = members[max(0, pos - MARGEN_FOTOS + 1) : pos + 1]
                side += members[pos + 1 : pos + 1 + MARGEN_FOTOS]
                for i in side:
                    excluded.setdefault(i, frontier)
        excluded_margin = [
            {
                "original": rows[i]["image"],
                "session": rows[i]["session"],
                "shape": rows[i]["shape"],
                "color": rows[i]["color"],
                "captured_utc": rows[i]["captured_utc"],
                "block": block_of[i],
                "group": group_id[find(i)],
                "subset_without_margin": subset[i],
                "frontier": excluded[i],
            }
            for i in sorted(excluded)
        ]
        items = [
            dict(
                original=r["image"],
                derived=derived[r["image"]],
                normalizations=linked.get(r["image"], []),
                session=r["session"],
                shape=r["shape"],
                color=r["color"],
                subset=subset[i],
                block=block_of[i],
                group=group_id[find(i)],
                captured_utc=r["captured_utc"],
                sha256=r["sha256"],
                review=reviews[r["image"]]["review"],
                eligible_for_training=reviews[r["image"]]["review"] == "aceptada"
                and r["sha256"] is not None,
            )
            for i, r in enumerate(rows)
            if i not in excluded
        ]

        # --- Conteos (sin las fotos excluidas por margen) ---
        summary = {}
        for name in SUBSETS:
            selected = [r for r in items if r["subset"] == name]
            summary[name] = {
                "total": len(selected),
                "shapes": {
                    k: sum(r["shape"] == k for r in selected)
                    for k in POSITIVE_SHAPES + ("no_objetivo",)
                },
                "colors": {
                    k: sum(r["color"] == k for r in selected)
                    for k in POSITIVE_COLORS + ("sin_color",)
                },
                # Solo positivos: un negativo (con o sin color) no cuenta.
                "positive_colors": {
                    k: sum(
                        r["color"] == k and r["shape"] in POSITIVE_SHAPES
                        for r in selected
                    )
                    for k in POSITIVE_COLORS
                },
                "shape_color": {
                    shape: {
                        k: sum(r["shape"] == shape and r["color"] == k for r in selected)
                        for k in POSITIVE_COLORS
                        + (("sin_color",) if shape == "no_objetivo" else ())
                    }
                    for shape in POSITIVE_SHAPES + ("no_objetivo",)
                },
            }

        # --- Habilitación y advertencias (cada causa nombra su motivo) ---
        ready = True
        missing_time = [r["image"] for r in rows if r["t"] is None]
        if missing_time:
            ready = False
            warnings.append(
                f"{len(missing_time)} originales sin captured_utc válido (p. ej. "
                f"{missing_time[0]}): orden temporal y ráfagas no verificables; "
                "división NO habilitada para entrenamiento"
            )
        if not reserved:
            ready = False
            warnings.append(NO_RESERVED_TEST)
        for name in SUBSETS:
            missing = [s for s in POSITIVE_SHAPES if summary[name]["shapes"][s] == 0]
            if missing:
                ready = False
                warnings.append(
                    f"Formas sin muestras en {name}: {', '.join(missing)} "
                    f"({name}=0); división NO habilitada para entrenamiento"
                )
        for color in POSITIVE_COLORS:
            for name in SUBSETS:
                count = summary[name]["positive_colors"][color]
                minimum = MIN_COLOR_TRAIN if name == "train" else MIN_COLOR_EVAL
                if count == 0:
                    ready = False
                    warnings.append(
                        f"Color {color} sin positivos en {name} ({name}=0): "
                        "división NO habilitada para entrenamiento"
                    )
                elif count < minimum:
                    warnings.append(
                        f"Pocos positivos de color {color} en {name} ({name}={count}; "
                        f"se recomiendan >= {minimum}). Aviso informativo, no bloquea"
                    )
        train_negatives = summary["train"]["shapes"]["no_objetivo"]
        if train_negatives < MIN_TRAIN_NEGATIVES:
            ready = False
            warnings.append(
                f"Pocos negativos en entrenamiento (train={train_negatives}; "
                f"se requieren >= {MIN_TRAIN_NEGATIVES}): división NO habilitada "
                "para entrenamiento"
            )
        if reserved:
            reserved_negatives = sum(
                r["shape"] == "no_objetivo" and r["session"] in reserved
                for r in items
            )
            if not reserved_negatives:
                warnings.append(
                    f"La sesión reservada para prueba ({', '.join(reserved)}) no "
                    "aporta negativos (test=0 de esa sesión): no_objetivo no se "
                    "evalúa de forma independiente. Aviso informativo, no bloquea"
                )
        if pulled:
            warnings.append(
                f"{pulled} fotos de sesiones no reservadas pasan a test por "
                "duplicado/ráfaga con la sesión reservada (evita fuga). Aviso "
                "informativo, no bloquea"
            )
        merged = [g for g in order if len(group_blocks[g]) > 1]
        if merged:
            biggest = max(merged, key=lambda g: (sizes[g], group_id[g]))
            warnings.append(
                f"Duplicados/ráfagas unen bloques: {len(merged)} grupos con varios "
                f"bloques; el mayor ({group_id[biggest]}) tiene {sizes[biggest]} "
                "fotos y es indivisible. Aviso informativo, no bloquea"
            )
        for cls in sorted(classes):
            n_blocks = sum(len(group_blocks[g]) for g in classes[cls])
            if n_blocks >= 2 and len(classes[cls]) < 2:
                warnings.append(
                    f"Clase {cls[0]}/{cls[1]}: {n_blocks} bloques unidos en un solo "
                    "grupo por duplicado/ráfaga; sin validation para esa clase. "
                    "Aviso informativo, no bloquea"
                )
        if excluded:
            warnings.append(
                f"Margen temporal: {len(excluded)} fotos excluidas en {frontiers} "
                f"fronteras entre subconjuntos ({MARGEN_FOTOS} por lado); listadas "
                "en excluded_margin"
            )
        if any(
            item.get("review") != "aceptada"
            for group in linked.values()
            for item in group
        ):
            ready = False
            warnings.append(
                "Nuevas normalizaciones pendientes de revisión individual; no habilitadas para entrenamiento"
            )
        if any(not r["eligible_for_training"] for r in items):
            ready = False
            warnings.append(
                "Hay muestras sin revisar: esta división NO está habilitada para entrenamiento"
            )

        session_subsets = {}
        for i, r in enumerate(rows):
            session_subsets.setdefault(r["session"], set()).add(subset[i])
        result = {
            "schema_version": BLOCKS_SCHEMA_VERSION,
            "mode": "bloques",
            "valid": True,
            "training_ready": ready,
            "seed": seed,
            "scope": BLOCK_SCOPE,
            "parameters": {
                "bloque_fotos": BLOQUE_FOTOS,
                "bloque_min_fotos": BLOQUE_MIN_FOTOS,
                "margen_fotos": MARGEN_FOTOS,
                "rafaga_ventana_s": window,
                "fraccion_validacion": FRACCION_VALIDACION,
                "min_color_eval": MIN_COLOR_EVAL,
                "min_color_train": MIN_COLOR_TRAIN,
                "min_train_negatives": MIN_TRAIN_NEGATIVES,
                "reserved_test_auto": auto,
            },
            "reserved_test": reserved,
            # Vacío a propósito: en este modo una sesión puede repartirse entre
            # train y validation; la asignación está en items[].subset.
            "sessions": {},
            "session_subsets": {
                s: [n for n in SUBSETS if n in v]
                for s, v in sorted(session_subsets.items())
            },
            "groups": [
                {
                    "id": group_id[g],
                    "subset": subset_of[g],
                    "shape": label_of[g][0],
                    "color": label_of[g][1],
                    "photos": sizes[g],
                    "sessions": sorted({rows[i]["session"] for i in members_of[g]}),
                    "blocks": [
                        {
                            "id": b,
                            "photos": len(blocks[b]),
                            "first_utc": rows[blocks[b][0]]["captured_utc"],
                            "last_utc": rows[blocks[b][-1]]["captured_utc"],
                        }
                        for b in group_blocks[g]
                    ],
                    "linked_by": sorted(linked_by[g]),
                }
                for g in order
            ],
            "items": items,
            "excluded_margin": excluded_margin,
            "summary": summary,
            "warnings": warnings,
        }
        if resolution.corrections_present:
            result["corrections_digest"] = resolution.corrections_digest
        commit(
            root,
            {
                "metadata/split_sessions.json": json.dumps(
                    result, ensure_ascii=False, indent=2
                ).encode("utf-8")
            },
        )
        return result


def describe_split(result):
    """Texto legible de una división (esquema 2 "sesiones" o 3 "bloques").

    No lee ni escribe archivos. Acepta también el marcador de invalidación
    ``{"valid": false, "reason": ...}`` y archivos antiguos sin ``mode``.
    """
    if not isinstance(result, dict):
        return "split_sessions.json ilegible"
    if result.get("valid") is not True:
        return "División no válida: " + str(result.get("reason", "regenerar división"))
    mode = result.get("mode", "sesiones")
    lines = []
    if mode == "bloques":
        lines.append(f'División por bloques de tiempo · semilla {result.get("seed")}')
        lines.append(
            "Sesión reservada para prueba: "
            + (", ".join(result.get("reserved_test") or []) or "ninguna")
        )
        lines.append(result.get("scope") or BLOCK_SCOPE)
    else:
        lines.append(f'División por sesiones · semilla {result.get("seed")}')
    lines.append(f'Habilitada para entrenamiento: {result.get("training_ready")}')
    lines.append("")
    for subset, summary in (result.get("summary") or {}).items():
        lines.append(f'{subset}: {summary.get("total")} originales')
        lines.append(f'Formas: {summary.get("shapes")}')
        lines.append(f'Colores: {summary.get("colors")}')
        if "positive_colors" in summary:
            lines.append(f'Colores (solo positivos): {summary["positive_colors"]}')
        lines.append("")
    if mode == "bloques":
        lines.append(
            f'Excluidas por margen temporal: {len(result.get("excluded_margin") or [])}'
        )
        lines.append("")
    # El alcance ya encabeza el texto; no se repite entre las advertencias.
    lines.extend(w for w in result.get("warnings") or [] if w != BLOCK_SCOPE)
    return "\n".join(lines)
