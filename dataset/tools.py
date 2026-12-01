"""Revisión persistente y división reproducible por sesiones y duplicados."""

import csv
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


def split_sessions(root, seed=42):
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
        hashes, derived = {}, {}
        warnings = [
            "Porcentajes aproximados por grupos completos; revisar balance y diversidad."
        ]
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
                    parent[find(row["session"])] = find(previous["session"])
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
                    parent[find(row["session"])] = find(previous["session"])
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
                        parent[find(row["session"])] = find(previous["session"])
                    else:
                        hashes[dg] = row
            derived[name] = cp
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
