"""Pruebas de app/contracts.py (M1). Datos sintéticos en memoria; sin E/S."""

import ast
import dataclasses
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

from app import contracts as c

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64
SHA2 = "b" * 64


def ident(**kw):
    base = dict(generation="g1", frame_id=10, vision_revision=2, received_at=100.0,
                provenance="fixture_prueba")
    base.update(kw)
    return c.ObservationIdentity(**base)


def model(**kw):
    base = dict(version="v1", sha256=SHA, preprocessing_id="pp1-0011223344556677")
    base.update(kw)
    return c.ModelIdentity(**base)


def shape(**kw):
    base = dict(track_id=7, generation="g1", vision_revision=2, provenance="fixture_prueba",
                model=model(), state="confirmada", label="cubo", confidence=0.9,
                frames_agree=3, frames_seen=5, crop_px=60,
                sources=(ident(frame_id=8, received_at=99.5), ident(frame_id=10)))
    base.update(kw)
    return c.TrackShape(**base)


def target(**kw):
    base = dict(track_id=7, color="rojo", box=(10, 20, 30, 40), ex=-0.2, size_norm=0.3,
                bottom_y=0.7, in_grip_roi=False, confirmed_frames=4, shape=shape())
    base.update(kw)
    return c.TargetEstimate(**base)


def caps(**kw):
    base = dict(max_ms=200, allowed_patterns=("girar_izquierda", "girar_derecha"))
    base.update(kw)
    return c.MotionCaps(**base)


def trace(**kw):
    base = dict(
        memberships={"ex": {"izquierda": 0.7, "centro": 0.3}},
        fired_rules=(c.RuleFiring("R1", {"ex.izquierda": 0.7}, 0.7, "girar_izquierda.corto"),),
        pattern_scores={"girar_izquierda": 0.7},
        centroid_ms=120.0,
        aggregated_summary={"area": 12.5},
        adjustments=(),
    )
    base.update(kw)
    return c.FuzzyTrace(**base)


def outcome(**kw):
    base = dict(kind="drive", accepted=True, status="ok", evidence="visual",
                pattern="adelante", ms=120, servo=None, submitted_at=10.0, ack_at=10.05,
                observed=ident(frame_id=11, received_at=10.8), ex_delta=-0.1,
                proximity_delta=0.05, notes=())
    base.update(kw)
    return c.ActuationOutcome(**base)


def classification(**kw):
    base = dict(identity=ident(), track_id=7, label="cubo",
                probs={"cubo": 0.8, "cilindro": 0.1, "prisma_triangular": 0.05,
                       "no_objetivo": 0.05},
                confidence=0.8, margin=0.7, accepted=True, reason="umbral_superado",
                model=model(), inference_ms=3.2)
    base.update(kw)
    return c.ShapeClassification(**base)


class ConstantsTest(unittest.TestCase):
    def test_constants_match_spec(self):
        self.assertEqual(c.CONTRACT_VERSION, 2)  # M24b: contrato v2 aprobado (04/12/2026)
        self.assertEqual(c.PROVENANCES, ("camara_real", "fixture_prueba"))
        self.assertEqual(c.CLASS_LABELS, c.SHAPES + ("no_objetivo",))
        self.assertEqual(len(c.CORE_PATTERNS), 6)
        self.assertEqual(len(c.OUTCOME_STATUSES), 9)

    def test_core_patterns_exist_in_app_config(self):
        from app.config import PATTERNS
        for name in c.CORE_PATTERNS:
            self.assertIn(name, PATTERNS)


class ProvenanceTest(unittest.TestCase):
    def test_known_sources(self):
        self.assertEqual(c.provenance_from_frame_source("camara_real"), "camara_real")
        self.assertEqual(c.provenance_from_frame_source("fixture_prueba"), "fixture_prueba")
        with self.assertRaises(ValueError):
            c.provenance_from_frame_source("simulacion")

    def test_frame_default_source_is_mapped(self):
        from app.models import Frame
        frame = Frame(1, 0.0, np.zeros((2, 2, 3), np.uint8))
        self.assertEqual(c.provenance_from_frame_source(frame.source), "camara_real")

    def test_unknown_fails_closed(self):
        for bad in ("", "camara", "CAMARA_REAL", "simulador", "desconocido"):
            with self.assertRaises(ValueError):
                c.provenance_from_frame_source(bad)
        with self.assertRaises(TypeError):
            c.provenance_from_frame_source(None)


class ImmutabilityTest(unittest.TestCase):
    def test_crop_is_frozen_copy(self):
        source = np.zeros((8, 9, 3), np.uint8)
        req = c.CropRequest(ident(), 7, (1, 2, 9, 8), source, 8)
        self.assertFalse(req.crop.flags.writeable)
        self.assertTrue(req.crop.flags.c_contiguous)
        with self.assertRaises(ValueError):
            req.crop[0, 0, 0] = 5
        source[0, 0, 0] = 99
        self.assertEqual(int(req.crop[0, 0, 0]), 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            req.track_id = 8

    def test_non_contiguous_crop_is_copied(self):
        big = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
        view = big[::2, ::2]
        req = c.CropRequest(ident(), 7, (0, 0, 5, 5), view, 5)
        self.assertTrue(req.crop.flags.c_contiguous)
        np.testing.assert_array_equal(req.crop, view)

    def test_nested_mapping_frozen_and_detached(self):
        mem = {"ex": {"izquierda": 0.7}}
        tr = trace(memberships=mem)
        mem["ex"]["izquierda"] = 0.1
        mem["nuevo"] = {}
        self.assertEqual(tr.memberships["ex"]["izquierda"], 0.7)
        self.assertNotIn("nuevo", tr.memberships)
        with self.assertRaises(TypeError):
            tr.memberships["ex"]["izquierda"] = 0.0
        with self.assertRaises(TypeError):
            tr.memberships["otro"] = {}

    def test_probs_frozen_and_detached(self):
        probs = {"cubo": 0.5, "cilindro": 0.5}
        sc = classification(probs=probs, label="cubo", confidence=0.5, margin=0.0)
        probs["cubo"] = 0.0
        self.assertEqual(sc.probs["cubo"], 0.5)
        with self.assertRaises(TypeError):
            sc.probs["cubo"] = 1.0

    def test_sequences_become_tuples(self):
        sources = [ident(frame_id=8), ident(frame_id=10)]
        ts = shape(sources=sources)
        sources.append(ident(frame_id=99))
        self.assertIsInstance(ts.sources, tuple)
        self.assertEqual(len(ts.sources), 2)
        mc = caps(allowed_patterns=["adelante"])
        self.assertEqual(mc.allowed_patterns, ("adelante",))
        notes = ["a"]
        oc = outcome(notes=notes)
        notes.append("b")
        self.assertEqual(oc.notes, ("a",))

    def test_freeze_value(self):
        frozen = c.freeze_value({"a": [1, {"b": {2, 1}}], "c": np.ones(3)})
        self.assertEqual(frozen["a"][0], 1)
        self.assertIsInstance(frozen["a"], tuple)
        self.assertEqual(frozen["a"][1]["b"], (1, 2))
        self.assertFalse(frozen["c"].flags.writeable)
        with self.assertRaises(TypeError):
            frozen["a"] = 3
        with self.assertRaises(TypeError):
            c.freeze_value(object())
        with self.assertRaises(TypeError):
            c.freeze_value({(1, 2): 3})
        with self.assertRaises(TypeError):
            c.freeze_array([1, 2])

    def test_to_jsonable_omits_arrays_and_serializes(self):
        req = c.CropRequest(ident(), 7, (1, 2, 9, 8), np.full((8, 9, 3), 7, np.uint8), 8)
        data = req.to_jsonable()
        text = json.dumps(data)
        self.assertNotIn("[7, 7", text)
        self.assertEqual(data["crop"]["array"]["shape"], [8, 9, 3])
        self.assertEqual(data["crop"]["array"]["dtype"], "uint8")
        self.assertEqual(len(data["crop"]["array"]["sha256_16"]), 16)

    def test_to_jsonable_drops_secret_keys(self):
        data = c.to_jsonable({"api_key": "x", "Password": "y", "ok": 1})
        self.assertEqual(data, {"ok": 1})

    def test_full_record_serializes(self):
        decision = c.Decision(c.BehaviorStage.ALINEAR, c.ActionKind.MOVE, "alineacion", 7,
                              None, caps(), None, "objetivo_desalineado")
        fz = c.FuzzyOutput("mover", c.MotionRequest("girar_izquierda", 120), trace())
        rec = c.CycleRecord("propuesta", "camara_real", c.BehaviorStage.ALINEAR, 3, 10.0,
                            10.25, decision, fz, outcome())
        data = json.loads(rec.to_json_line())
        self.assertEqual(data["contract_version"], 2)
        self.assertEqual(data["stage"], "alinear")
        self.assertEqual(data["decision"]["kind"], "move")
        self.assertEqual(data["fuzzy"]["motion"]["ms"], 120)
        self.assertEqual(data["duration_ms"], 250.0)


class IdentityTest(unittest.TestCase):
    def test_scope_and_age(self):
        i = ident()
        self.assertEqual(i.scope, ("g1", 2, "fixture_prueba"))
        self.assertAlmostEqual(i.age(100.5), 0.5)
        self.assertEqual(i.age(50.0), 0.0)

    def test_rejections(self):
        bad = [
            dict(generation=""), dict(generation=3), dict(frame_id=-1), dict(frame_id=1.5),
            dict(frame_id=True), dict(vision_revision=-1), dict(received_at=math.nan),
            dict(received_at=math.inf), dict(received_at=-1.0), dict(provenance="otra"),
            dict(content_digest="XYZ"), dict(content_digest="a" * 65), dict(content_digest=""),
            dict(content_digest="ABCD"),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                ident(**kw)
        self.assertEqual(ident(content_digest="0f" * 8).content_digest, "0f" * 8)
        with self.assertRaises(ValueError):
            ident().age(math.nan)


class ModelAndClassificationTest(unittest.TestCase):
    def test_model_validation(self):
        for kw in (dict(sha256="a" * 63), dict(sha256="g" * 64), dict(sha256="A" * 64),
                   dict(version=""), dict(preprocessing_id="")):
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                model(**kw)

    def test_crop_request_validation(self):
        good = np.zeros((4, 4, 3), np.uint8)
        cases = [
            dict(crop=np.zeros((4, 4), np.uint8)), dict(crop=np.zeros((4, 4, 3), np.float32)),
            dict(crop=np.zeros((0, 4, 3), np.uint8)), dict(crop_px=0), dict(track_id=0),
            dict(box=(0, 0, 0, 4)), dict(box=(0, 0, 4)), dict(box=(-1, 0, 4, 4)),
            dict(box=(0.5, 0, 4, 4)), dict(crop=[[1]]),
        ]
        for kw in cases:
            args = dict(identity=ident(), track_id=7, box=(0, 0, 4, 4), crop=good, crop_px=4)
            args.update(kw)
            with self.subTest(kw=list(kw)), self.assertRaises((ValueError, TypeError)):
                c.CropRequest(**args)

    def test_crop_request_has_no_color(self):
        names = {f.name for f in dataclasses.fields(c.CropRequest)}
        self.assertNotIn("color", names)

    def test_classification_rules(self):
        classification()
        classification(label="desconocido", accepted=False, reason="margen_insuficiente")
        bad = [
            dict(label="esfera"),
            dict(probs={"cubo": 0.5, "cilindro": 0.3}),
            dict(probs={"cubo": 1.2, "cilindro": -0.2}),
            dict(probs={"cubo": 0.9, "rojo": 0.1}),
            dict(probs={"cubo": math.nan, "cilindro": 1.0}),
            dict(probs={}),
            dict(confidence=1.1), dict(margin=-0.1), dict(inference_ms=-1),
            dict(accepted="si"), dict(label="desconocido", accepted=True),
            dict(label="cilindro", probs={"cubo": 1.0}),
            dict(model=None),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                classification(**kw)

    def test_probability_tolerance(self):
        classification(probs={"cubo": 0.9995, "no_objetivo": 0.0}, confidence=0.9995)
        with self.assertRaises(ValueError):
            classification(probs={"cubo": 0.998, "no_objetivo": 0.0})


class TrackShapeTest(unittest.TestCase):
    def test_invariants(self):
        c.TrackShape(7, "g1", 2, "fixture_prueba", None, "sin_modelo", None, None, 0, 0, 0, ())
        shape(state="pendiente", label=None, confidence=None, frames_agree=1)
        shape(state="rechazada", label="no_objetivo")
        bad = [
            dict(state="sin_modelo"),
            dict(state="sin_modelo", model=None, label="cubo", confidence=None),
            dict(state="sin_modelo", model=None, label=None, confidence=0.5),
            dict(state="confirmada", label="no_objetivo"),
            dict(state="confirmada", label=None),
            dict(state="confirmada", model=None),
            dict(frames_agree=0),
            dict(sources=()),
            dict(sources=(ident(generation="g0"),)),
            dict(sources=(ident(vision_revision=3),)),
            dict(sources=(ident(provenance="camara_real"),)),
            dict(frames_agree=6, frames_seen=5),
            dict(state="pendiente", label="cubo"),
            dict(state="incierta", label="cilindro"),
            dict(state="rechazada", label="cubo"),
            dict(state="otro"),
            dict(confidence=1.5), dict(provenance="real"), dict(sources=("x",)),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                shape(**kw)

    def test_received_at_properties(self):
        ts = shape()
        self.assertEqual(ts.newest_received_at, 100.0)
        self.assertEqual(ts.oldest_received_at, 99.5)
        empty = shape(state="pendiente", label=None, confidence=None, sources=(), frames_agree=0)
        self.assertIsNone(empty.newest_received_at)

    def valid(self, ts=None, identity=None, track_id=7, mdl="same", now=100.3, max_age=0.8):
        ts = ts or shape()
        mdl = model() if mdl == "same" else mdl
        return ts.is_valid_for(identity or ident(), track_id, mdl, now, max_age)

    def test_ok(self):
        self.assertEqual(self.valid(), (True, "ok"))
        self.assertEqual(self.valid(now=100.8), (True, "ok"))

    def test_sin_modelo(self):
        ts = c.TrackShape(7, "g1", 2, "fixture_prueba", None, "sin_modelo", None, None, 0, 0, 0, ())
        self.assertEqual(self.valid(ts), (False, "sin_modelo"))

    def test_track_distinto(self):
        self.assertEqual(self.valid(track_id=8), (False, "track_distinto"))

    def test_generacion_distinta(self):
        self.assertEqual(self.valid(identity=ident(generation="g2")), (False, "generacion_distinta"))

    def test_revision_visual_distinta(self):
        self.assertEqual(self.valid(identity=ident(vision_revision=3)),
                         (False, "revision_visual_distinta"))

    def test_procedencia_distinta(self):
        self.assertEqual(self.valid(identity=ident(provenance="camara_real")),
                         (False, "procedencia_distinta"))

    def test_modelo_distinto(self):
        self.assertEqual(self.valid(mdl=model(sha256=SHA2)), (False, "modelo_distinto"))
        self.assertEqual(self.valid(mdl=model(preprocessing_id="pp1-otro")),
                         (False, "modelo_distinto"))
        self.assertEqual(self.valid(mdl=None), (False, "modelo_distinto"))
        # Cambiar solo la versión textual no invalida si artefacto y preprocesamiento coinciden.
        self.assertEqual(self.valid(mdl=model(version="v1-renombrado")), (True, "ok"))

    def test_sin_fuentes(self):
        ts = shape(state="pendiente", label=None, confidence=None, sources=(), frames_agree=0)
        self.assertEqual(self.valid(ts), (False, "sin_fuentes"))

    def test_obsoleta(self):
        self.assertEqual(self.valid(now=100.81), (False, "obsoleta"))

    def test_check_order(self):
        # Todo falla a la vez: gana el primero de la lista normativa.
        everything = dict(identity=ident(generation="g9", vision_revision=9,
                                         provenance="camara_real"),
                          track_id=99, mdl=model(sha256=SHA2), now=1e6)
        sin = c.TrackShape(7, "g1", 2, "fixture_prueba", None, "sin_modelo", None, None, 0, 0, 0, ())
        self.assertEqual(self.valid(sin, **everything)[1], "sin_modelo")
        expected = ["track_distinto", "generacion_distinta", "revision_visual_distinta",
                    "procedencia_distinta", "modelo_distinto", "obsoleta"]
        stages = [dict(everything)]
        stages.append({**stages[-1], "track_id": 7})
        stages.append({**stages[-1], "identity": ident(vision_revision=9, provenance="camara_real")})
        stages.append({**stages[-1], "identity": ident(provenance="camara_real")})
        stages.append({**stages[-1], "identity": ident()})
        stages.append({**stages[-1], "mdl": model()})
        for kw, code in zip(stages, expected):
            with self.subTest(code=code):
                self.assertEqual(self.valid(**kw), (False, code))
        no_sources = shape(state="pendiente", label=None, confidence=None, sources=(),
                           frames_agree=0)
        self.assertEqual(self.valid(no_sources, now=1e6), (False, "sin_fuentes"))
        self.assertEqual(c.VALIDITY_CODES[1:], ("sin_modelo",) + tuple(expected[:5])
                         + ("sin_fuentes", "obsoleta"))

    def test_bad_arguments(self):
        with self.assertRaises(TypeError):
            shape().is_valid_for("g1", 7, model(), 1.0, 1.0)
        with self.assertRaises(ValueError):
            shape().is_valid_for(ident(), 7, model(), math.nan, 1.0)


class PerceptTest(unittest.TestCase):
    def test_valid(self):
        p = c.Percept(ident(), [target()], [c.MarkerEstimate(0, "Cubos", 0.1, 0.2, True)], 4.0)
        self.assertIsInstance(p.targets, tuple)
        self.assertIs(p.target(7), p.targets[0])
        self.assertIsNone(p.target(8))

    def test_rejects_foreign_shapes(self):
        foreign = [
            shape(generation="g0", sources=(ident(generation="g0"),)),
            shape(vision_revision=1, sources=(ident(vision_revision=1),)),
            shape(provenance="camara_real", sources=(ident(provenance="camara_real"),)),
            shape(track_id=8),
        ]
        for ts in foreign:
            with self.subTest(ts=ts.scope + (ts.track_id,)), self.assertRaises(ValueError):
                c.Percept(ident(), (target(shape=ts),), (), 1.0)

    def test_rejects_duplicates_and_types(self):
        with self.assertRaises(ValueError):
            c.Percept(ident(), (target(), target()), (), 1.0)
        with self.assertRaises(TypeError):
            c.Percept(ident(), ("x",), (), 1.0)
        with self.assertRaises(ValueError):
            c.Percept(ident(), (), (), -1.0)

    def test_target_validation(self):
        bad = [dict(color="amarillo"), dict(ex=2.5), dict(ex=math.nan), dict(size_norm=1.6),
               dict(bottom_y=1.1), dict(in_grip_roi=1), dict(confirmed_frames=-1),
               dict(shape=None), dict(box=(0, 0, 0, 0))]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                target(**kw)

    def test_marker_validation(self):
        for args in ((-1, None, 0.0, 0.1, True), (0, None, 3.0, 0.1, True),
                     (0, None, 0.0, 0.1, "si"), (0, "", 0.0, 0.1, True)):
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError)):
                c.MarkerEstimate(*args)


class DecisionTest(unittest.TestCase):
    def test_valid_kinds(self):
        S, K = c.BehaviorStage, c.ActionKind
        c.Decision(S.BUSCAR, K.MOVE, "busqueda", None, 0, caps(), None, "buscar_marcador")
        c.Decision(S.RECOGER, K.SERVO, None, 7, None, None, c.ServoIntent("garra", 35), "cerrar")
        c.Decision(S.RECOGER, K.ENABLE_SERVO, None, 7, None, None, c.ServoIntent("base", 75), "x")
        c.Decision(S.ALINEAR, K.WAIT, None, 7, None, None, None, "esperar_frame")
        c.Decision(S.ABORTADO, K.ABORT, None, None, None, None, None, "fin", "objetivo_perdido")
        c.Decision(S.COMPLETADO, K.DONE, None, None, None, None, None, "fin")

    def test_invariants(self):
        S, K = c.BehaviorStage, c.ActionKind
        bad = [
            (S.ALINEAR, K.MOVE, None, 7, None, caps(), None, "r"),
            (S.ALINEAR, K.MOVE, "otro", 7, None, caps(), None, "r"),
            (S.ALINEAR, K.MOVE, "alineacion", 7, None, None, None, "r"),
            (S.ALINEAR, K.MOVE, "alineacion", None, None, caps(), None, "r"),
            (S.RECOGER, K.SERVO, None, 7, None, None, None, "r"),
            (S.RECOGER, K.ENABLE_SERVO, None, 7, None, None, None, "r"),
            (S.ABORTADO, K.ABORT, None, None, None, None, None, "r"),
            (S.ALINEAR, K.WAIT, "alineacion", 7, None, caps(), None, "r"),
            (S.ALINEAR, K.WAIT, None, 7, None, None, c.ServoIntent("garra", 40), "r"),
            (S.ALINEAR, K.WAIT, None, 7, None, None, None, "r", "x"),
            ("alinear", K.WAIT, None, 7, None, None, None, "r"),
            (S.ALINEAR, "wait", None, 7, None, None, None, "r"),
            (S.ALINEAR, K.WAIT, None, 7, None, None, None, ""),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError)):
                c.Decision(*args)

    def test_caps_and_servo(self):
        for kw in (dict(max_ms=49), dict(max_ms=701), dict(allowed_patterns=()),
                   dict(allowed_patterns=("diagonal_frente_izquierda",)),
                   dict(allowed_patterns=("adelante", "adelante")), dict(max_ms=100.0)):
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                caps(**kw)
        for args in (("brazo", 40), ("garra", 181), ("garra", 40.5), ("garra", -1)):
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError)):
                c.ServoIntent(*args)

    def test_stage_is_distinct_from_existing(self):
        from ai.heuristics import Stage
        self.assertEqual(len(c.BehaviorStage), 13)  # v2 (M24b): + BUSCAR_ESTACION
        self.assertIsNot(c.BehaviorStage, Stage)


class FuzzyTest(unittest.TestCase):
    def test_output_invariant(self):
        c.FuzzyOutput("mover", c.MotionRequest("adelante", 50), trace())
        for status in ("zona_muerta", "en_rango", "precision_insuficiente", "sin_datos"):
            c.FuzzyOutput(status, None, trace(centroid_ms=None))
        with self.assertRaises(ValueError):
            c.FuzzyOutput("mover", None, trace())
        with self.assertRaises(ValueError):
            c.FuzzyOutput("en_rango", c.MotionRequest("adelante", 100), trace())
        with self.assertRaises(ValueError):
            c.FuzzyOutput("parar", None, trace())

    def test_no_zero_ms_pulse(self):
        for ms in (0, 49, 701, 100.0, True):
            with self.subTest(ms=ms), self.assertRaises((ValueError, TypeError)):
                c.MotionRequest("adelante", ms)
        with self.assertRaises(ValueError):
            c.MotionRequest("parar", 100)

    def test_input_and_last(self):
        last = c.LastMotion("girar_derecha", 100, 0.4, 0.1, None, None)
        fi = c.FuzzyInput("alineacion", 0.3, None, caps(), {"girar_derecha": 80}, last)
        with self.assertRaises(TypeError):
            fi.min_effective_ms["girar_derecha"] = 10
        bad = [dict(profile="otro"), dict(ex=math.inf), dict(proximity=1.2),
               dict(min_effective_ms={"volar": 80}), dict(min_effective_ms={"adelante": 30}),
               dict(min_effective_ms={"adelante": 80.0}), dict(caps=None), dict(last="x")]
        for kw in bad:
            args = dict(profile="alineacion", ex=0.3, proximity=0.5, caps=caps(),
                        min_effective_ms={"adelante": 80}, last=None)
            args.update(kw)
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                c.FuzzyInput(**args)
        for args in (("x", 100, 0.0, None, None, None), ("adelante", 20, 0.0, None, None, None),
                     ("adelante", 100, 3.0, None, None, None),
                     ("adelante", 100, 0.0, None, 1.5, None)):
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError)):
                c.LastMotion(*args)

    def test_trace_validation(self):
        bad = [dict(memberships={"ex": {"a": 1.5}}), dict(memberships={"ex": 0.5}),
               dict(fired_rules=("R1",)), dict(pattern_scores={"volar": 1.0}),
               dict(pattern_scores={"adelante": -1.0}), dict(centroid_ms=-5.0),
               dict(aggregated_summary={"area": math.nan}), dict(adjustments=(1,))]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                trace(**kw)
        with self.assertRaises(ValueError):
            c.RuleFiring("R1", {"a": 0.5}, 1.5, "x")


class OutcomeTest(unittest.TestCase):
    def test_valid_variants(self):
        outcome()
        outcome(evidence="solo_tiempo", observed=None)
        outcome(kind="servo", pattern=None, ms=None, servo=c.ServoIntent("garra", 35),
                evidence="solo_tiempo", observed=None, ex_delta=None, proximity_delta=None)
        outcome(kind="enable", pattern=None, ms=None, servo=c.ServoIntent("base", 75),
                evidence="ninguna", observed=None)
        for status in ("rechazada", "timeout", "cancelada"):
            outcome(accepted=False, status=status, evidence="ninguna", observed=None, ack_at=None)

    def test_invariants(self):
        servo = c.ServoIntent("garra", 35)
        bad = [
            dict(evidence="visual", observed=None),
            dict(kind="servo", pattern=None, ms=None, servo=servo, evidence="visual"),
            dict(kind="enable", pattern=None, ms=None, servo=servo, evidence="visual"),
            dict(accepted=False, status="ok", evidence="ninguna", observed=None),
            dict(accepted=False, status="sin_efecto", evidence="ninguna", observed=None),
            dict(kind="drive", pattern=None),
            dict(kind="drive", servo=servo),
            dict(kind="servo", servo=None, pattern=None, ms=None, evidence="ninguna"),
            dict(kind="servo", servo=servo, evidence="ninguna"),
            dict(ack_at=9.0),
            dict(kind="mover"), dict(status="bien"), dict(evidence="intuicion"),
            dict(ms=0), dict(accepted=1), dict(notes=(3,)), dict(submitted_at=math.nan),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                outcome(**kw)


class PortsTest(unittest.TestCase):
    def test_motion_port_has_no_arm_verify_release(self):
        members = {n for n in vars(c.MotionPort) if not n.startswith("_")}
        self.assertEqual(members, {"submit_drive", "submit_servo", "enable_servo", "stop"})
        for forbidden in ("arm", "verify", "release"):
            self.assertFalse(hasattr(c.MotionPort, forbidden))

    def test_observation_port_is_read_only(self):
        members = {n for n in vars(c.ObservationPort) if not n.startswith("_")}
        self.assertEqual(members, {"latest_percept", "now"})

    def test_cycle_record_validation(self):
        with self.assertRaises(ValueError):
            c.CycleRecord("manual", "camara_real", c.BehaviorStage.BUSCAR, 0, 1.0, 2.0)
        with self.assertRaises(ValueError):
            c.CycleRecord("propuesta", "camara_real", c.BehaviorStage.BUSCAR, 0, 2.0, 1.0)
        with self.assertRaises(TypeError):
            c.CycleRecord("propuesta", "camara_real", c.BehaviorStage.BUSCAR, 0, 1.0, 2.0,
                          decision="x")


NEW_MODULES = ("app/contracts.py", "app/contract_adapters.py", "app/autonomy_config.py",
               "app/pulse_table.py", "ai/preprocess.py")


def imported_roots(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


class StaticImportsTest(unittest.TestCase):
    def test_only_stdlib_numpy_and_cv2_in_preprocess(self):
        project = {"app", "ai"}
        for path in NEW_MODULES:
            with self.subTest(path=path):
                roots = imported_roots(path)
                third = {r for r in roots if r not in sys.stdlib_module_names and r not in project}
                allowed = {"numpy", "cv2"} if path == "ai/preprocess.py" else {"numpy"}
                self.assertLessEqual(third, allowed)
                self.assertFalse(roots & {"hardware", "control", "ui", "dataset", "tensorflow",
                                          "keras", "requests"})

    def test_contracts_is_pure(self):
        roots = imported_roots("app/contracts.py")
        self.assertLessEqual(roots - set(sys.stdlib_module_names), {"numpy"})


if __name__ == "__main__":
    unittest.main()
