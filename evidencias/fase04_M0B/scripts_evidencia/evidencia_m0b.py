"""Evidencias de M0b: equivalencia de split_sessions y demostración sobre COPIA temporal.

Uso (desde la raíz del worktree):
  python evidencias/fase04_M0B/scripts_evidencia/evidencia_m0b.py \
      --base-sha <sha> --suspects <sospechosas.csv de M0> [--snapshot <instantanea.json de M0>] \
      --output evidencias/fase04_M0B

- Nunca escribe en el dataset del worktree: lo copia a un directorio temporal y
  verifica con hash + mtime_ns que el original queda idéntico.
- Compara byte a byte split_sessions.json del código BASE (git show) frente al
  código nuevo, sin archivo de correcciones, sobre datos sintéticos y sobre la copia.
- Las salidas sustituyen rutas locales por marcadores.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dataset import labels  # noqa: E402
from dataset import review_tool as rt  # noqa: E402
from dataset.tools import review  # noqa: E402
from scripts.dataset_review import main as cli  # noqa: E402
from tests.test_labels import make_dataset  # noqa: E402


def tree_state(root):
    state = {}
    for path in sorted(Path(root).rglob("*")):
        # Solo datos (como la instantánea de M0): sin código del paquete dataset.
        if path.is_file() and path.suffix not in (".py", ".pyc") and "__pycache__" not in path.parts:
            state[path.relative_to(root).as_posix()] = (
                hashlib.sha256(path.read_bytes()).hexdigest(),
                path.stat().st_mtime_ns,
            )
    return state


def base_tools(sha, folder):
    source = subprocess.run(
        ["git", "show", f"{sha}:dataset/tools.py"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    path = Path(folder) / "tools_base.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("tools_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_split(fn, root):
    try:
        fn(root)
    except ValueError as exc:
        return "ValueError: " + str(exc), None
    return "ok", (Path(root) / "metadata/split_sessions.json").read_bytes()


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli(list(args))
    return code, out.getvalue(), err.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--suspects", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    (out / "equivalencia_split").mkdir(parents=True, exist_ok=True)
    (out / "demo_copia_temporal").mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "dataset"
    before = tree_state(dataset)
    report = {"base_sha": args.base_sha}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        old = base_tools(args.base_sha, temp)
        from dataset.tools import split_sessions as new_split

        # 1) Sintético: 6 sesiones, dos copias idénticas.
        synthetic_a, _ = make_dataset(temp / "sint_a", sessions=6)
        synthetic_b, _ = make_dataset(temp / "sint_b", sessions=6)
        old_result = run_split(old.split_sessions, synthetic_a)
        new_result = run_split(new_split, synthetic_b)
        report["sintetico"] = {
            "base": old_result[0],
            "nuevo": new_result[0],
            "bytes_identicos": old_result == new_result,
            "sha256_base": old_result[1] and hashlib.sha256(old_result[1]).hexdigest(),
            "sha256_nuevo": new_result[1] and hashlib.sha256(new_result[1]).hexdigest(),
        }
        # 2) Copia del dataset real (dos copias; el original no se toca).
        real_a, real_b = temp / "real_a" / "dataset", temp / "real_b" / "dataset"
        shutil.copytree(dataset, real_a)
        shutil.copytree(dataset, real_b)
        old_real = run_split(old.split_sessions, real_a)
        new_real = run_split(new_split, real_b)
        report["copia_real"] = {
            "base": old_real[0],
            "nuevo": new_real[0],
            "resultado_identico": old_real == new_real,
        }
        current = review(real_b)
        effective = labels.effective_records(real_b)
        report["copia_real"]["effective_records_igual_a_review"] = [
            r["original"] for r in current
        ] == [r["original"] for r in effective] and all(
            (a["shape"], a["color"], a["session"], a["review"])
            == (b["shape"], b["color"], b["session"], b["review_state"])
            for a, b in zip(current, effective)
        )
        report["copia_real"]["originales"] = len(effective)
        # 3) ¿sospechosas.csv corresponde a este dataset? (instantánea de M0)
        if args.snapshot:
            snap = json.loads(args.snapshot.read_text(encoding="utf-8"))["files"]
            live = {k: v[0] for k, v in before.items()}
            report["instantanea_m0_coincide"] = {
                k: v["sha256"] for k, v in snap.items()
            } == live
        # 4) Demo CLI sobre la copia (real_c): solo lectura + simulación.
        real_c = temp / "real_c" / "dataset"
        shutil.copytree(dataset, real_c)
        project = real_c.parent
        common = ["--project-root", str(project), "--dataset-root", str(real_c)]
        demo = []

        def record(title, *cli_args):
            code, stdout, stderr = run_cli(*common, *cli_args)
            text = f"$ dataset_review.py {' '.join(cli_args)}\n(código {code})\n{stdout}{stderr}"
            for raw, mark in (
                (str(temp), "<copia_temporal>"),
                (str(args.suspects.parent), "<entrada_m0>"),
                (str(ROOT), "<worktree>"),
            ):
                text = text.replace(raw, mark)
            demo.append(f"## {title}\n\n```text\n{text}```\n")
            return code

        record("Resumen de la etiqueta efectiva", "summary")
        record("Cola priorizada desde sospechosas.csv de M0", "suspects", str(args.suspects), "--limit", "25")
        template = temp / "plantilla_sospechosas.csv"
        record(
            "Plantilla solo con sospechosas",
            "export-template",
            "--output",
            str(template),
            "--only-suspects",
            str(args.suspects),
        )
        record("Simulación de la plantilla sin editar (0 eventos)", "apply", str(template))
        rows = rt.parse_template(template.read_bytes())
        pairs = [r for r in rows if r["reason"].startswith("M0: " + labels.PAIR_CUBE_CYLINDER)]
        for row in pairs:
            row["flags_set"] = "duplicada_rafaga"
        mech = temp / "plantilla_ejemplo_mecanico.csv"
        mech.write_bytes(rt.render_template([{k: r[k] for k in rt.TEMPLATE_COLUMNS} for r in rows]))
        record(
            "Simulación MECÁNICA (marca duplicada_rafaga en los pares; NO es una decisión de etiquetado)",
            "apply",
            str(mech),
            "--dry-run",
        )
        record("Historial (vacío: no se aplicó nada)", "history")
        report["demo_sin_escrituras_en_copia"] = not (real_c / labels.CORRECTIONS).exists()
        report["plantilla_sospechosas_filas"] = len(rows)
        report["pares_cubo_cilindro_en_plantilla"] = len(pairs)
        (out / "demo_copia_temporal" / "DEMO_COPIA_TEMPORAL.md").write_text(
            "# Demostración M0b sobre COPIA temporal del dataset del worktree\n\n"
            "Solo lectura y simulación (`apply` sin `--yes`). No se revisaron ni "
            "corrigieron etiquetas reales.\n\n" + "\n".join(demo),
            encoding="utf-8",
        )
    after = tree_state(dataset)
    report["dataset_worktree_intacto"] = before == after
    report["archivos_dataset_worktree"] = len(after)
    (out / "equivalencia_split" / "resultado.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["dataset_worktree_intacto"] else 1


if __name__ == "__main__":
    sys.exit(main())
