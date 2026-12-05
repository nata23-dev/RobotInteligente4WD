"""Autorización local enclavada; el firmware conserva su propia autoridad.

M5 añade el **propietario exclusivo de sesión** (plan v2 §4.2):

* ``session_owner`` se fija únicamente cuando el despachador acepta un ``arm``
  y vuelve a ``None`` en **todas** las rutas de ``invalidate()`` (STOP, cambio
  de modo, pérdida de enlace, caducidad del lease, cierre, configuración).
* ``require(owner, generation)`` exige conexión, sesión viva, misma generación,
  ``owner == session_owner`` y ``OWNER_FOR_MODE[mode] == owner``. Manual y
  autónomo son mutuamente excluyentes; STOP no pasa por aquí.
* La autorización de armado autónomo es de **un solo uso**, ligada a la
  generación vigente y con caducidad. Solo la emite el ``Controller`` tras una
  confirmación explícita del operador y solo la consume el despachador.
"""

from dataclasses import dataclass, field
import secrets
import threading
import time
import types

OWNER_MANUAL = "manual"
OWNER_AUTONOMOUS = "autonomo"
OWNERS = (OWNER_MANUAL, OWNER_AUTONOMOUS)
# Modo de la aplicación → único propietario que puede armar y ordenar.
# En ``dataset`` nadie puede armar ni mover.
OWNER_FOR_MODE = types.MappingProxyType(
    {"manual": OWNER_MANUAL, "automatico": OWNER_AUTONOMOUS, "dataset": None}
)


@dataclass(frozen=True)
class ArmAuthorization:
    """Testigo de un solo uso para armar como ``autonomo``.

    No concede nada por sí mismo: el despachador lo compara con el único
    testigo pendiente en ``Safety`` y lo consume en el primer intento.
    """

    token: str = field(repr=False)
    generation: int
    issued_at: float
    expires_at: float


class Safety:
    def __init__(self):
        self.lock = threading.RLock()
        self.connected = False
        self.session = 0
        self.session_owner = None
        # Instante monotónico en que se aceptó el armado vigente (0 sin sesión).
        self.session_started_at = 0.0
        self.generation = 0
        self.mode = 'automatico'
        self.status = 'Desarmado / conexión sin verificar'
        self.controller_at = 0.
        self._pending_authorization = None

    def touch(self):
        with self.lock:
            self.controller_at = time.monotonic()

    def invalidate(self, status):
        with self.lock:
            self.generation += 1
            self.session = 0
            self.session_owner = None
            self.session_started_at = 0.0
            # Una autorización pendiente pertenece a la generación anterior.
            self._pending_authorization = None
            self.status = status

    def require(self, owner, generation):
        with self.lock:
            if (
                not self.connected
                or not self.session
                or generation != self.generation
                or owner not in OWNERS
                or owner != self.session_owner
                or OWNER_FOR_MODE.get(self.mode) != owner
            ):
                raise PermissionError(
                    'Orden bloqueada: conexión, sesión o propietario no autorizado'
                )

    # -- autorización de armado autónomo (un solo uso) -----------------------

    def issue_arm_authorization(self, ttl_s):
        """Emite (y sustituye) la única autorización pendiente.

        Solo la llama ``Controller.authorize_autonomous_arm`` tras la
        confirmación explícita del operador. Nunca la recibe el Runner.
        """
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not ttl_s > 0:
            raise ValueError('ttl_s: número positivo')
        with self.lock:
            if self.mode != 'automatico':
                raise PermissionError('Autorización autónoma solo en modo Automático')
            if self.session:
                raise PermissionError('Hay una sesión activa; detenga antes de autorizar')
            now = time.monotonic()
            auth = ArmAuthorization(
                secrets.token_hex(16), self.generation, now, now + float(ttl_s)
            )
            self._pending_authorization = auth
            return auth

    def cancel_arm_authorization(self):
        with self.lock:
            self._pending_authorization = None

    def has_pending_authorization(self):
        with self.lock:
            return self._pending_authorization is not None

    def consume_arm_authorization(self, authorization):
        """Consume el testigo; cualquier fallo es ``PermissionError``.

        El testigo pendiente se descarta en el primer intento, sea válido o
        no: una autorización nunca sirve para dos intentos de armado.
        """
        with self.lock:
            pending = self._pending_authorization
            self._pending_authorization = None
            if not isinstance(authorization, ArmAuthorization) or pending is None:
                raise PermissionError('Armado autónomo sin autorización vigente')
            if not secrets.compare_digest(authorization.token, pending.token):
                raise PermissionError('Autorización de armado desconocida o reutilizada')
            if authorization.generation != self.generation or pending.generation != self.generation:
                raise PermissionError('Autorización de armado de otra generación')
            if time.monotonic() > pending.expires_at:
                raise PermissionError('Autorización de armado caducada')

    def snapshot(self):
        with self.lock:
            return {'connected': self.connected, 'session_authorized': bool(self.session),
                    'session_owner': self.session_owner,
                    'generation': self.generation, 'mode': self.mode, 'safety': self.status}
