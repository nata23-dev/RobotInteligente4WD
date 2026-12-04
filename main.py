"""Punto único de entrada de la aplicación física Robot Inteligente 4WD."""
import argparse
import sys
import struct


def main():
    if sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        raise SystemExit('Use Python 3.12 de 64 bits y el entorno .venv del proyecto')
    parser = argparse.ArgumentParser(description='Robot Inteligente 4WD · Aplicación física')
    parser.add_argument('--smoke-ui', action='store_true', help='Abrir GUI física desarmada, verificar cuatro pestañas y cerrar')
    args = parser.parse_args()
    from app.application import Application, setup_logging
    from ui.main_window import MainWindow
    listener = setup_logging()
    app = None
    try:
        app = Application()
        window = MainWindow(app)
        if args.smoke_ui:
            def inspect():
                assert window.tabs.index('end') == 4
                assert not app.dispatcher.safety.session
                print('GUI: cuatro pestañas, Automático principal, inicio desarmado; robot físico')
                window.close()
            window.after(1800, inspect)
        window.mainloop()
        if app.close_error:
            raise RuntimeError('Cierre incompleto: ' + app.close_error)
    finally:
        if app and not app.closed:
            app.close()
        listener.stop()


if __name__ == '__main__':
    main()
