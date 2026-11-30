"""Inventario y respaldo NO destructivos del dataset real (módulo M0).

Subórdenes (todas de solo lectura sobre el dataset):
  inventory  inventario, calidad, duplicados, perfiles y sospechosas
  backup     respaldo ZIP exclusivo, verificado por hash
  verify     verificación de un respaldo (y comparación con el dataset vivo)

Orden recomendado: cerrar la aplicación → backup → verify → inventory.
Códigos de salida: 0 correcto · 1 hallazgos críticos o fallo · 2 uso incorrecto.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import inventory as inv  # noqa: E402

READ_ONLY_NOTICE = (
    "Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del "
    "dataset."
)


def _console_utf8():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def say(message):
    print(message, file=sys.stderr, flush=True)


def _common(parser):
    parser.add_argument(
        "--project-root",
        type=Path,
        default=ROOT,
        help="raíz del repositorio (por defecto, la del script)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="raíz del dataset; tiene prioridad sobre config.local.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="configuración de la que SOLO se lee 'dataset_dir' "
        "(por defecto <project-root>/config.local.json)",
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="dataset_inventory",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory", help="inventario de solo lectura")
    _common(p)
    p.add_argument("--output", type=Path, default=None,
                   help="carpeta de salida (por defecto <project-root>/.tools/inventarios/inventario_<UTC>)")
    p.add_argument("--snapshot", type=Path, default=None,
                   help="guarda además la instantánea de integridad en esta ruta")
    p.add_argument("--compare", type=Path, default=None,
                   help="compara con una instantánea anterior (original alterado ⇒ salida 1)")
    p.add_argument("--profile", default="ambos",
                   help="inicial_rojo | final_nueve | ambos (o un perfil de --profile-file)")
    p.add_argument("--profile-file", type=Path, default=None,
                   help="JSON {nombre: perfil} que sobrescribe/añade perfiles")
    p.add_argument("--contactos", action="store_true",
                   help="genera hojas de contactos PNG por sesión×forma")
    p.add_argument("--ocultar-rutas", action="store_true",
                   help="omite rutas absolutas externas al proyecto en los informes")
    p.add_argument("--sin-git", action="store_true",
                   help="no consulta el estado Git de los originales")
    b = sub.add_parser("backup", help="respaldo ZIP verificado")
    _common(b)
    b.add_argument("--destino", type=Path, default=None,
                   help="ZIP o carpeta destino (por defecto <project-root>/.tools/backups/)")
    b.add_argument("--confirmo-destino-privado", action="store_true",
                   help="acepta un destino fuera de .tools/ cuando Git no puede comprobarlo")
    b.add_argument("--ocultar-rutas", action="store_true",
                   help="no guarda la ruta absoluta del dataset en el manifiesto")
    v = sub.add_parser("verify", help="verifica un respaldo")
    _common(v)
    v.add_argument("zip", type=Path, help="respaldo .zip a verificar")
    v.add_argument("--against-live", action="store_true",
                   help="compara además con el dataset actual (solo lectura)")
    return parser


def _resolve(args):
    info = inv.resolve_root(args.project_root, args.dataset_root, args.config)
    say(READ_ONLY_NOTICE)
    say(f"Raíz del dataset: {info['path']}  (procedencia: {info['origin']})")
    for message in info["warnings"]:
        say("ADVERTENCIA: " + message)
    return info


def _pending_warning(root):
    tree = inv.scan_tree(root)
    journals = [r for r in tree["files"] if r.startswith("metadata/transactions/")]
    temps = [r for r in tree["files"] if r.endswith(".tmp")]
    if journals or temps:
        say(
            f"ADVERTENCIA: {len(journals)} archivo(s) de transacción y {len(temps)} *.tmp. "
            "La aplicación ejecutará recuperación al arrancar: respalde primero y ábrala "
            "solo después de decidir."
        )


def cmd_inventory(args):
    profiles = inv.load_profiles(args.profile_file)
    if args.profile == "ambos":
        selected = [n for n in ("inicial_rojo", "final_nueve") if n in profiles] + [
            n for n in profiles if n not in ("inicial_rojo", "final_nueve")
        ]
    elif args.profile in profiles:
        selected = [args.profile]
    else:
        raise inv.InventoryError(
            f"Perfil desconocido: {args.profile}; disponibles: {', '.join(profiles)} o ambos"
        )
    info = _resolve(args)
    _pending_warning(info["path"])
    result = inv.run_inventory(
        info,
        output=args.output,
        snapshot_path=args.snapshot,
        compare_path=args.compare,
        profiles=profiles,
        selected=selected,
        contacts=args.contactos,
        hide_paths=args.ocultar_rutas,
        use_git=not args.sin_git,
        progress=say,
    )
    report = result["report"]
    print(f"Informe: {result['output']}")
    counts = report["conteos"]
    print(f"Originales reales: {counts['originales_reales']}  por clase: "
          f"{json.dumps(counts['por_forma_color'], ensure_ascii=False)}")
    for name, profile in report["perfiles"].items():
        print(f"Perfil {name}: {profile['nivel']} {profile['nivel_nombre']}"
              + (" (provisional)" if profile["provisional"] else ""))
        for line in profile["incumple_C2"][:12]:
            print(f"  - {line}")
    print(f"Sospechosas: {report['sospechosas']['total']} "
          f"{json.dumps(report['sospechosas']['por_razon'], ensure_ascii=False)}")
    for warning in report["advertencias"]:
        say("ADVERTENCIA: " + warning)
    if report["criticas"]:
        for item in report["criticas"]:
            say(f"ALERTA CRÍTICA: {item['tipo']} {item['ruta']} {item.get('detalle', '')}")
        return 1
    return 0


def cmd_backup(args):
    say("Cierre la aplicación Robot Inteligente antes de respaldar.")
    info = _resolve(args)
    _pending_warning(info["path"])
    try:
        result = inv.backup(
            info,
            args.destino,
            confirmed=args.confirmo_destino_privado,
            progress=say,
            hide_paths=args.ocultar_rutas,
        )
    except KeyboardInterrupt:
        say("Respaldo interrumpido: el origen no se alteró; lo producido quedó como *.fallido.")
        return 1
    if result["estado"] != "correcto":
        say(f"RESPALDO FALLIDO: {result.get('causa')}")
        if result.get("conservado_como"):
            say(f"Se conservó lo producido en: {result['conservado_como']}")
        return 1
    print(f"Respaldo correcto: {result['destino']}")
    print(f"Archivos: {result['archivos']}  SHA-256 del ZIP: {result['zip_sha256']}")
    print(f"Manifiesto externo: {result['manifiesto_externo']}")
    print("El respaldo es PRIVADO: no lo publique ni lo añada a Git.")
    return 0


def cmd_verify(args):
    info = _resolve(args) if args.against_live else None
    result = inv.verify_backup(args.zip, info)
    print(f"Respaldo: {args.zip}")
    print(f"Archivos en el manifiesto: {result['archivos_en_manifiesto']}  "
          f"(creado {result['creado_utc']})")
    print("Integridad (CRC y SHA-256): " + ("correcta" if result["ok"] else "CON PROBLEMAS"))
    for problem in result["problemas"][:50]:
        print(f"  - {problem}")
    if "contra_vivo" in result:
        live = result["contra_vivo"]
        print(f"Contra el dataset vivo: añadidos {len(live['añadidos'])}, ausentes "
              f"{len(live['ausentes'])}, modificados {len(live['modificados'])}, "
              f"solo mtime {len(live['solo_mtime'])}")
    for item in result["criticas"]:
        say(f"ALERTA CRÍTICA: {item['tipo']} {item['ruta']}")
    return 0 if result["ok"] and not result["criticas"] else 1


def main(argv=None):
    _console_utf8()
    args = build_parser().parse_args(argv)
    try:
        return {"inventory": cmd_inventory, "backup": cmd_backup,
                "verify": cmd_verify}[args.command](args)
    except inv.InventoryError as error:
        say(f"ERROR: {error}")
        return 2
    except FileExistsError as error:
        say(f"ERROR: no se sobrescribe un archivo existente: {error.filename or error}")
        return 2
    except KeyboardInterrupt:
        say("Interrumpido por el usuario; el dataset no se modificó.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
