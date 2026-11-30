"""Revisión y corrección NO destructiva de etiquetas del dataset (módulo M0b).

Subórdenes:
  summary          conteos de la etiqueta efectiva (solo lectura)
  suspects CSV     cola priorizada desde sospechosas.csv de M0 (solo lectura)
  export-template  plantilla CSV editable (solo lectura del dataset)
  apply CSV        aplica una plantilla: simula por defecto; --yes escribe todo o nada
  history          historial de eventos
  revert ID        deshace un evento (simula sin --yes)

Las correcciones viven en metadata/label_corrections.jsonl; images/, derived/,
manifest.csv y vision_v2.jsonl no se modifican nunca.
Códigos de salida: 0 correcto · 1 error o validación · 2 uso incorrecto.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import labels  # noqa: E402
from dataset import review_tool as rt  # noqa: E402


class CliError(Exception):
    """Error que termina con código 1 y un mensaje claro."""


def _console_utf8():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def say(message):
    print(message, file=sys.stderr, flush=True)


def resolve_dataset_root(project_root, dataset_root=None, config=None):
    """Igual que M0: de la configuración solo se lee la clave ``dataset_dir``."""
    project_root = Path(os.path.abspath(str(project_root)))
    if dataset_root is not None:
        path = Path(os.path.abspath(str(dataset_root)))
    else:
        config_path = Path(config) if config else project_root / "config.local.json"
        value = "dataset"
        if config_path.is_file():
            try:
                data = json.loads(config_path.read_bytes().decode("utf-8-sig"))
            except (OSError, UnicodeDecodeError, ValueError):
                say(f"{config_path.name} ilegible; se usa 'dataset' (no se muestra su contenido)")
                data = None
            raw = data.get("dataset_dir") if isinstance(data, dict) else None
            if isinstance(raw, str) and raw.strip():
                value = raw
        candidate = Path(value)
        path = Path(
            os.path.abspath(
                str(candidate if candidate.is_absolute() else project_root / candidate)
            )
        )
    if not path.is_dir():
        raise CliError(f"La raíz del dataset no existe o no es un directorio: {path}")
    return path, project_root


def _outside(path, dataset_root):
    path = Path(os.path.abspath(str(path)))
    if path.is_relative_to(dataset_root):
        raise CliError("La salida no puede escribirse dentro del dataset")
    return path


def _write_output(path, data, overwrite):
    """Escribe la plantilla FUERA del dataset (exclusiva salvo --overwrite)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("wb" if overwrite else "xb") as stream:
            stream.write(data)
    except FileExistsError as exc:
        raise CliError(f"{path.name} ya existe; use --overwrite u otro nombre") from exc


def _print_findings(findings, limit=20):
    for item in list(findings)[:limit]:
        say("Hallazgo: " + item)
    if len(findings) > limit:
        say(f"… y {len(findings) - limit} hallazgos más")


def _load_suspects(path, resolution):
    shapes = {r["original"]: r["shape"] for r in resolution.records}
    try:
        return labels.read_suspects(Path(path), labels=shapes)
    except OSError as exc:
        raise CliError(f"No se pudo leer {Path(path).name}: {exc}") from exc
    except labels.SuspectFormatError as exc:
        raise CliError(str(exc)) from exc


def cmd_summary(args, root, project_root):
    resolution = labels.resolve(root)
    data = labels.summarize(resolution)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(f"Originales: {data['total']} · revisadas {data['revisadas']}/{data['total']}")
        for key, title in (
            ("por_forma", "Forma"),
            ("por_color", "Color"),
            ("por_sesion", "Sesión"),
            ("por_estado", "Estado"),
            ("por_fuente", "Fuente"),
        ):
            print(f"{title}: " + " · ".join(f"{k} {v}" for k, v in data[key].items()))
        print(
            "Aceptadas por forma: "
            + " · ".join(
                f"{k} {v['aceptadas']}/{v['total']}"
                for k, v in data["cobertura_aceptadas"].items()
            )
        )
        print(f"Corregidas: {data['corregidas']} · con marcas: {data['con_marcas']}")
        marks = " · ".join(f"{k} {v}" for k, v in data["marcas"].items() if v)
        print("Marcas (no excluyen; solo 'rechazada' excluye): " + (marks or "ninguna"))
        print(f"Eventos: {data['eventos']} · desfasados: {data['desfasados']}")
        if data["transaccion_pendiente"]:
            print("Aviso: transacción pendiente; se muestra el estado previo")
    _print_findings(resolution.findings)
    return 0


def cmd_suspects(args, root, project_root):
    resolution = labels.resolve(root)
    result = _load_suspects(args.csv, resolution)
    for warning in result["global_warnings"]:
        print("AVISO GLOBAL · " + warning)
    queue = result["queue"]
    records = resolution.by_original()
    print(f"Cola de revisión: {len(queue)} originales (de {result['rows']} filas)")
    for index, item in enumerate(queue[: args.limit], 1):
        pair = f" · par con {', '.join(item['pair_with'])}" if item["pair_with"] else ""
        record = records[item["original"]]  # etiqueta efectiva actual, no la del CSV
        print(
            f"{index:4}. [{item['severity']}] {', '.join(item['reasons'])} · "
            f"{item['original']} ({record['shape']}/{record['color']}, {record['session']}){pair}"
        )
    _print_findings(result["findings"])
    return 0


def cmd_export(args, root, project_root):
    output = _outside(args.output, root)
    resolution = labels.resolve(root)
    originals, reasons = None, None
    if args.only_suspects:
        result = _load_suspects(args.only_suspects, resolution)
        originals = [i["original"] for i in result["queue"]]
        reasons = {i["original"]: "M0: " + ", ".join(i["reasons"]) for i in result["queue"]}
        for warning in result["global_warnings"]:
            say("AVISO GLOBAL · " + warning)
        _print_findings(result["findings"])
    rows = rt.template_rows(resolution, originals, args.session, reasons)
    _write_output(output, rt.render_template(rows), args.overwrite)
    print(f"Plantilla con {len(rows)} filas: {output}")
    print("Edite new_shape/new_color/negative_kind/flags_set/flags_clear/review/reason y")
    print("ejecute: apply <plantilla> (simulación) y luego apply <plantilla> --yes")
    return 0


_describe = labels.describe_event


def _print_plan(result):
    counts = {}
    for event in result["events"]:
        counts[event["kind"]] = counts.get(event["kind"], 0) + 1
    print(
        f"Eventos: {len(result['events'])} "
        + (f"({', '.join(f'{k} {v}' for k, v in counts.items())})" if counts else "")
        + f" · sin cambios: {len(result['skipped'])}"
    )
    for event in result["events"][:50]:
        print(f"  {event['original']}: {_describe(event)}")
    if len(result["events"]) > 50:
        print(f"  … y {len(result['events']) - 50} más")
    for warning in result.get("warnings", []):
        say("Aviso: " + warning)


def cmd_apply(args, root, project_root):
    if args.dry_run and args.yes:
        raise SystemExit(_usage("apply: --dry-run y --yes son incompatibles"))
    try:
        rows = rt.parse_template(Path(args.csv).read_bytes())
    except OSError as exc:
        raise CliError(f"No se pudo leer la plantilla: {exc}") from exc
    backup = project_root / ".tools" / "backups"
    try:
        result = rt.apply_batch(
            root, rows, dry_run=not args.yes, reviewer=args.reviewer, backup_dir=backup
        )
    except rt.ReviewError as exc:
        say("Validación fallida; NO se aplicó nada:")
        say(str(exc))
        return 1
    if result["errors"]:
        say("Validación fallida; NO se aplicaría nada:")
        for error in result["errors"]:
            say("  " + error)
        return 1
    _print_plan(result)
    if args.yes:
        print(
            "Aplicado en una sola transacción. Regenere la división."
            if result["applied"]
            else "Nada que aplicar (la plantilla ya está reflejada)."
        )
    else:
        print("SIMULACIÓN: no se escribió nada. Repita con --yes para aplicar.")
    return 0


def cmd_history(args, root, project_root):
    resolution = labels.resolve(root)
    events = [
        e for e in resolution.events if not args.original or e["original"] == args.original
    ]
    for event in events:
        print(
            f"{event['utc']} · {event['event_id']} · {event['kind']} · {event['status']} · "
            f"{event['original']} · {_describe(event)}"
            + (f" · {event['reason']}" if event.get("reason") else "")
        )
    if not events:
        print("Sin eventos.")
    _print_findings(resolution.findings)
    return 0


def cmd_revert(args, root, project_root):
    backup = project_root / ".tools" / "backups"
    try:
        result = rt.revert(
            root,
            args.event_id,
            reason=args.reason,
            reviewer=args.reviewer,
            dry_run=not args.yes,
            backup_dir=backup,
        )
    except rt.ReviewError as exc:
        say(str(exc))
        return 1
    if result["errors"]:
        for error in result["errors"]:
            say(error)
        return 1
    _print_plan(result)
    print("Revertido." if args.yes else "SIMULACIÓN: repita con --yes para revertir.")
    return 0


def _usage(message):
    say("Uso incorrecto: " + message)
    return 2


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="configuración de la que SOLO se lee 'dataset_dir'",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("summary", help="conteos de la etiqueta efectiva")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("suspects", help="cola priorizada desde sospechosas.csv")
    p.add_argument("csv", type=Path)
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(fn=cmd_suspects)
    p = sub.add_parser("export-template", help="plantilla CSV editable")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only-suspects", type=Path, default=None)
    p.add_argument("--session", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("apply", help="aplica una plantilla (simula sin --yes)")
    p.add_argument("csv", type=Path)
    p.add_argument("--dry-run", action="store_true", help="simular (por defecto)")
    p.add_argument("--yes", action="store_true", help="aplicar todo o nada")
    p.add_argument("--reviewer", default=rt.DEFAULT_REVIEWER)
    p.set_defaults(fn=cmd_apply)
    p = sub.add_parser("history", help="historial de eventos")
    p.add_argument("--original", default=None)
    p.set_defaults(fn=cmd_history)
    p = sub.add_parser("revert", help="deshace un evento (simula sin --yes)")
    p.add_argument("event_id")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--reason", default="")
    p.add_argument("--reviewer", default=rt.DEFAULT_REVIEWER)
    p.set_defaults(fn=cmd_revert)
    return parser


def main(argv=None):
    _console_utf8()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    try:
        root, project_root = resolve_dataset_root(
            args.project_root, args.dataset_root, args.config
        )
        return args.fn(args, root, project_root)
    except SystemExit as exc:
        return int(exc.code)
    except (CliError, rt.ReviewError) as exc:
        say(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
