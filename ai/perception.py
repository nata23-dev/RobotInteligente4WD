"""Percepción visual sin acceso al control o al transporte del robot."""

from dataclasses import dataclass, field, replace
import copy
import time
import cv2
import numpy as np
from app.models import Observation
from ai.transforms import normalize, digital
from ai.color_robusto import (
    RobustColorConfig,
    chromatic_mask,
    default_prior_calibration,
    estimate_color,
)
from app.video_diagnostics import VideoDiagnostics

STATIONS = {0: "Cubos", 1: "Cilindros", 2: "Prismas triangulares"}
PALETTE = {"rojo": (40, 45, 225), "verde": (60, 175, 55), "azul": (230, 125, 30)}
ALL_COLORS = ("rojo", "verde", "azul")


@dataclass(frozen=True)
class RobustDetectorParams:
    """Hiperparámetros declarados para ``PerceptionRobusta``."""

    s_min: int = 38
    v_min: int = 28
    v_spec: int = 245
    s_spec: int = 65
    chroma_min: float = 12.0
    score_floor: int = 58
    otsu_weight: float = 0.65
    otsu_cap: int = 125
    color_space: str = "lab"
    color_seg_mode: str = "lab_kmeans"
    color_min_score: float = 0.20
    color_min_margin: float = 0.12
    max_crop_side: int = 96
    crop_pad: float = 0.10


def _apply_reject_filters(
    config,
    color,
    box,
    centroid,
    area,
    stencil,
    hsv,
    lab,
    search_bounds,
    frame_shape,
):
    """Filtros opcionales de rechazo de falsos fondos (§2.3), con traza por motivo."""
    rej = config.get("reject")
    if not rej or not rej.get("enabled"):
        return []
    reasons = []
    h, w = frame_shape
    bx, by, bw, bh = box
    x0, y0, x1, y1 = search_bounds
    mask_bool = stencil > 0

    if rej.get("sv_floor_enabled") and color in rej.get("sv_floors", {}):
        s_floor, v_floor = rej["sv_floors"][color]
        if np.any(mask_bool):
            hsv_roi = hsv[by : by + bh, bx : bx + bw]
            s_med = float(np.median(hsv_roi[mask_bool, 1]))
            v_med = float(np.median(hsv_roi[mask_bool, 2]))
            if s_med < s_floor or v_med < v_floor:
                reasons.append(
                    f"Piso S/V insuficiente ({color}: S={s_med:.0f}/{s_floor}, V={v_med:.0f}/{v_floor})"
                )

    if rej.get("local_contrast_enabled") and np.any(mask_bool):
        ring_px = max(6, min(32, int(round(0.25 * max(bw, bh)))))
        rx0 = max(0, bx - ring_px)
        ry0 = max(0, by - ring_px)
        rx1 = min(w, bx + bw + ring_px)
        ry1 = min(h, by + bh + ring_px)
        local_fg = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
        local_fg[by - ry0 : by - ry0 + bh, bx - rx0 : bx - rx0 + bw] = stencil
        k_outer = 2 * ring_px + 1
        outer = cv2.dilate(local_fg, np.ones((k_outer, k_outer), np.uint8))
        inner = cv2.dilate(local_fg, np.ones((3, 3), np.uint8))
        ring_mask = (outer > 0) & (inner == 0)
        if int(np.count_nonzero(ring_mask)) >= 8:
            lab_win = lab[ry0:ry1, rx0:rx1].astype(np.float32)
            fg_mean = lab_win[local_fg > 0].mean(axis=0)
            bg_mean = lab_win[ring_mask].mean(axis=0)
            dL = (fg_mean[0] - bg_mean[0]) * (100.0 / 255.0)
            da = fg_mean[1] - bg_mean[1]
            db = fg_mean[2] - bg_mean[2]
            delta_e = float(np.sqrt(dL * dL + da * da + db * db))
            min_de = float(rej["min_delta_e"])
            if delta_e < min_de:
                reasons.append(
                    f"Contraste local insuficiente (ΔE={delta_e:.1f} < {min_de:.1f})"
                )

    if rej.get("border_or_oversize_enabled"):
        if bx <= x0 or by <= y0 or bx + bw >= x1 or by + bh >= y1:
            reasons.append("Contacto con borde (rechazo)")
        max_ratio = float(rej["max_candidate_area_ratio"])
        if area / max(1, w * h) > max_ratio:
            reasons.append(
                f"Área excesiva en cuadro ({area / max(1, w * h):.2f} > {max_ratio:.2f})"
            )

    if rej.get("exclude_roi_enabled"):
        ex, ey, ew, eh = rej["exclude_roi"]
        ex0, ey0 = int(ex * w), int(ey * h)
        ex1, ey1 = min(w, int((ex + ew) * w)), min(h, int((ey + eh) * h))
        cx, cy = centroid
        in_centroid = ex0 <= cx <= ex1 and ey0 <= cy <= ey1
        ix0, iy0 = max(bx, ex0), max(by, ey0)
        ix1, iy1 = min(bx + bw, ex1), min(by + bh, ey1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        overlap = inter / max(1, bw * bh)
        if in_centroid or overlap >= 0.50:
            reasons.append("Zona excluida del robot")

    return reasons


def _refine_box(box, stencil, color_mask, frame_shape, crop_refine):
    """Refina la caja del candidato cubriendo la figura completa con margen (§2.4.1)."""
    if not crop_refine or not crop_refine.get("enabled"):
        return box
    h, w = frame_shape
    bx, by, bw, bh = box
    rx, ry, rw, rh = bx, by, bw, bh

    if crop_refine.get("expand_connected", True) and color_mask is not None:
        pad_win = max(24, min(140, int(round(0.60 * max(bw, bh)))))
        wx0, wy0 = max(0, bx - pad_win), max(0, by - pad_win)
        wx1, wy1 = min(w, bx + bw + pad_win), min(h, by + bh + pad_win)
        sub_mask = color_mask[wy0:wy1, wx0:wx1]
        if cv2.countNonZero(sub_mask) > 0:
            seed = np.zeros_like(sub_mask)
            seed[by - wy0 : by - wy0 + bh, bx - wx0 : bx - wx0 + bw] = stencil
            dil_r = max(3, min(15, int(round(0.10 * max(bw, bh)))))
            k = 2 * dil_r + 1
            seed_dil = cv2.dilate(seed, np.ones((k, k), np.uint8))
            n_lbl, labels = cv2.connectedComponents(sub_mask, connectivity=8)
            if n_lbl > 1:
                touching = set(np.unique(labels[seed_dil > 0]).tolist())
                touching.discard(0)
                if touching:
                    merged = np.isin(labels, list(touching))
                    ys, xs = np.nonzero(merged)
                    if xs.size > 0:
                        rx = int(wx0 + xs.min())
                        ry = int(wy0 + ys.min())
                        rw = int(xs.max() - xs.min() + 1)
                        rh = int(ys.max() - ys.min() + 1)

    pad_ratio = float(crop_refine.get("pad_ratio", 0.08))
    if pad_ratio > 0.0:
        pad = int(round(pad_ratio * max(rw, rh)))
        x0 = max(0, rx - pad)
        y0 = max(0, ry - pad)
        x1 = min(w, rx + rw + pad)
        y1 = min(h, ry + rh + pad)
        rx, ry, rw, rh = x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    min_side = int(crop_refine.get("min_side_px", 16))
    if rw < min_side:
        diff = min_side - rw
        x0 = max(0, rx - diff // 2)
        x1 = min(w, x0 + min_side)
        x0 = max(0, x1 - min_side)
        rx, rw = x0, max(1, x1 - x0)
    if rh < min_side:
        diff = min_side - rh
        y0 = max(0, ry - diff // 2)
        y1 = min(h, y0 + min_side)
        y0 = max(0, y1 - min_side)
        ry, rh = y0, max(1, y1 - y0)

    return (int(rx), int(ry), int(rw), int(rh))


@dataclass(frozen=True)
class ObjectDetection:
    color: str
    box: tuple
    centroid: tuple
    area: float
    area_ratio: float
    position: tuple
    error_x: float
    apparent_size: float
    quality: float
    track_id: int | None = None
    confirmed: bool = False
    stable_centroid: tuple | None = None
    valid: bool = True
    reason: str = ""
    extent: float = 0.0
    fill_ratio: float = 0.0


@dataclass(frozen=True)
class Marker:
    id: int
    corners: tuple
    center: tuple
    apparent_size: float
    position: tuple
    error_x: float
    station: str | None
    valid: bool = True


@dataclass(frozen=True)
class Result:
    frame: object
    observation: Observation
    normalized: np.ndarray = field(repr=False)
    processing: np.ndarray = field(repr=False)
    masks: dict = field(repr=False)
    overlay: np.ndarray = field(repr=False)
    rejected: tuple = ()
    regions: tuple = ()


class Tracker:
    def __init__(self):
        self.previous = None
        self.misses = 0
        self.tracks = {}
        self.next_id = 1
        self.target_id = None
        self.identity = None
        self.current = ()

    def select(self, objects, config, frame=None):
        t = config["tracking"]
        now = time.monotonic()
        if frame is not None and now - frame.received_at > t["max_gap_s"]:
            self.tracks.clear()
            self.current = ()
            self.previous = None
            self.target_id = None
            return None, "Sin objetivo"
        identity = (frame.generation, frame.id) if frame else object()
        repeated = identity == self.identity
        self.identity = identity
        used = set()
        current = []
        for o in objects:
            eligible = [
                (np.linalg.norm(np.subtract(o.position, r["object"].position)), i)
                for i, r in self.tracks.items()
                if i not in used
                and r["object"].color == o.color
                and now - r["seen"] <= t["max_gap_s"]
                and max(o.area, r["object"].area)
                / max(1, min(o.area, r["object"].area))
                <= t["size_ratio_max"]
            ]
            eligible = [
                pair for pair in eligible if pair[0] <= config["tracking_radius"]
            ]
            if eligible:
                _, i = min(eligible)
                r = self.tracks[i]
                if not repeated:
                    r["hits"] = r["hits"] + 1 if r["misses"] == 0 else 1
                stable = tuple(
                    t["smoothing"] * a + (1 - t["smoothing"]) * b
                    for a, b in zip(
                        o.centroid, r["object"].stable_centroid or r["object"].centroid
                    )
                )
            else:
                i = self.next_id
                self.next_id += 1
                r = {"hits": 1, "misses": 0, "seen": now}
                self.tracks[i] = r
                stable = o.centroid
            used.add(i)
            previous_position = r.get("object", o).position
            position = tuple(
                t["smoothing"] * a + (1 - t["smoothing"]) * b
                for a, b in zip(o.position, previous_position)
            )
            rej = config.get("reject") or {}
            needed_hits = t["confirm_frames"]
            if (
                rej.get("enabled")
                and rej.get("temporal_blue_enabled")
                and o.color == "azul"
            ):
                needed_hits = max(needed_hits, int(rej.get("blue_confirm_frames", 3)))
            tracked = replace(
                o,
                track_id=i,
                confirmed=r["hits"] >= needed_hits,
                stable_centroid=stable,
                centroid=stable,
                position=position,
                error_x=2 * position[0] - 1,
            )
            r.update(object=tracked, misses=0)
            if not repeated:
                r["seen"] = now
            current.append(tracked)
        for i, r in list(self.tracks.items()):
            if i not in used and not repeated:
                r["misses"] += 1
                r["hits"] = 0
            if r["misses"] > config["lost_frames"] or now - r["seen"] > t["max_gap_s"]:
                del self.tracks[i]
        self.current = tuple(current)
        selected = next(
            (o for o in current if o.track_id == self.target_id and o.confirmed), None
        )
        if selected:
            self.previous = selected
            return selected, "Objetivo seguido"
        if self.target_id in self.tracks:
            self.previous = None
            return None, "Objetivo perdido"
        eligible = [o for o in current if o.confirmed]
        if not eligible:
            self.previous = None
            self.target_id = None
            return None, "Confirmando candidato" if current else "Sin objetivo"
        selected = max(
            eligible, key=lambda o: o.area_ratio * o.quality - 0.1 * abs(o.error_x)
        )
        self.target_id = selected.track_id
        self.previous = selected
        return selected, "Objetivo detectado"


class Perception:
    def __init__(self, config):
        self.diagnostics = VideoDiagnostics()
        self.config = copy.deepcopy(config)
        self.tracker = Tracker()
        self.generation = None
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(dictionary)

    def process(self, frame):
        started = time.perf_counter()
        c = self.config
        if self.generation != frame.generation:
            self.tracker = Tracker()
            self.generation = frame.generation
        normalized = normalize(frame.image, c)
        image = digital(normalized, c["digital"])
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks, objects, rejected, regions = {}, [], [], []
        search = c["search_roi"]
        rect = search["rect"] if search["enabled"] else [0.0, 0.0, 1.0, 1.0]
        sx, sy, sw, sh = rect
        x0, y0 = int(sx * w), int(sy * h)
        x1, y1 = min(w, int((sx + sw) * w)), min(h, int((sy + sh) * h))
        roi_mask = np.zeros((h, w), np.uint8)
        roi_mask[y0:y1, x0:x1] = 255
        enabled_colors = set(c.get("enabled_colors", ("rojo", "verde", "azul")))
        for color, ranges in c["hsv"].items():
            mask = np.zeros((h, w), np.uint8)
            if color not in enabled_colors:
                masks[color] = mask
                continue
            for index, r in enumerate(ranges):
                if not c["interval_meta"][color][index]["enabled"]:
                    continue
                mask = cv2.bitwise_or(
                    mask, cv2.inRange(hsv, np.array(r[:3]), np.array(r[3:]))
                )
            for operation, size in (
                (cv2.MORPH_OPEN, c["open_kernel"]),
                (cv2.MORPH_CLOSE, c["close_kernel"]),
            ):
                mask = cv2.morphologyEx(
                    mask, operation, np.ones((size, size), np.uint8)
                )
            masks[color] = cv2.bitwise_and(mask, roi_mask)
        masks["combinada"] = cv2.bitwise_or(
            cv2.bitwise_or(masks["rojo"], masks["verde"]), masks["azul"]
        )
        rej_enabled = bool((c.get("reject") or {}).get("enabled"))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) if rej_enabled else None
        crop_refine_cfg = c.get("crop_refine")
        contours, _ = cv2.findContours(
            masks["combinada"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            moments = cv2.moments(contour)
            if not moments["m00"]:
                continue
            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            box = cv2.boundingRect(contour)
            bx, by, bw, bh = box
            stencil = np.zeros((bh, bw), np.uint8)
            local = contour - np.array([[[bx, by]]])
            cv2.drawContours(stencil, [local], -1, 255, -1)
            pixels = max(1, cv2.countNonZero(stencil))
            coverage = {
                color: cv2.countNonZero(
                    cv2.bitwise_and(m[by : by + bh, bx : bx + bw], stencil)
                )
                / pixels
                for color, m in masks.items()
                if color != "combinada"
            }
            colors = [color for color, ratio in coverage.items() if ratio >= 0.15]
            color = colors[0] if len(colors) == 1 else "incierto"
            position = (x / max(1, w - 1), y / max(1, h - 1))
            solidity = min(1.0, area / max(1, cv2.contourArea(cv2.convexHull(contour))))
            extent = area / (bw * bh)
            fill = coverage.get(color, 0.0)
            f = c["filters"]
            reason = []
            if color == "incierto":
                reason.append("Color ambiguo entre categorías")
            if (
                not c["min_area"] <= area <= c["max_area_ratio"] * w * h
                or area / (w * h) < f["min_area_ratio"]
            ):
                reason.append("Área fuera del perfil")
            if bw < f["min_width"] or bh < f["min_height"]:
                reason.append("Dimensiones insuficientes")
            if not f["aspect_min"] <= bw / bh <= f["aspect_max"]:
                reason.append("Relación de aspecto")
            if (
                solidity < f["solidity_min"]
                or extent < f["extent_min"]
                or fill < f["fill_min"]
            ):
                reason.append("Solidez/extensión/proporción de color")
            if f["reject_border"] and (
                bx <= x0 or by <= y0 or bx + bw >= x1 or by + bh >= y1
            ):
                reason.append("Contacto con borde de búsqueda")
            if rej_enabled:
                reason.extend(
                    _apply_reject_filters(
                        c,
                        color,
                        box,
                        (x, y),
                        area,
                        stencil,
                        hsv,
                        lab,
                        (x0, y0, x1, y1),
                        (h, w),
                    )
                )
            final_box = (
                _refine_box(
                    box,
                    stencil,
                    masks.get(color),
                    (h, w),
                    crop_refine_cfg,
                )
                if not reason
                and crop_refine_cfg
                and crop_refine_cfg.get("enabled")
                else box
            )
            o = ObjectDetection(
                color,
                final_box,
                (x, y),
                area,
                area / (w * h),
                position,
                2 * position[0] - 1,
                (area / (w * h)) ** 0.5,
                solidity,
                valid=not reason,
                reason="; ".join(reason),
                extent=extent,
                fill_ratio=fill,
            )
            regions.append(o)
            (rejected if reason else objects).append(o)
        masks["combinada"] = cv2.bitwise_or(
            cv2.bitwise_or(masks["rojo"], masks["verde"]), masks["azul"]
        )
        return self._finish_frame(
            frame,
            started,
            normalized,
            image,
            masks,
            objects,
            rejected,
            regions,
            search,
            (x0, y0, x1, y1),
        )

    def _finish_frame(
        self,
        frame,
        started,
        normalized,
        image,
        masks,
        objects,
        rejected,
        regions,
        search,
        search_bounds,
    ):
        c = self.config
        h, w = image.shape[:2]
        x0, y0, x1, y1 = search_bounds
        objects.sort(key=lambda o: (o.color, o.box))
        tracked_at = time.perf_counter()
        self.diagnostics.sample('hsv_detection_ms', (tracked_at - started) * 1000)
        target, state = self.tracker.select(objects, c, frame)
        self.diagnostics.sample('tracking_ms', (time.perf_counter() - tracked_at) * 1000)
        objects = list(self.tracker.current)
        corners, ids, _ = self.detector.detectMarkers(normalized)
        markers = []
        if ids is not None:
            for points, marker_id in zip(corners, ids.flatten()):
                pts = points.reshape(4, 2)
                x, y = pts.mean(axis=0)
                position = float(x / max(1, w - 1)), float(y / max(1, h - 1))
                markers.append(
                    Marker(
                        int(marker_id),
                        tuple(tuple(float(v) for v in p) for p in pts),
                        (float(x), float(y)),
                        float(cv2.arcLength(pts, True) / 4),
                        position,
                        2 * position[0] - 1,
                        STATIONS.get(int(marker_id)),
                    )
                )
        overlay = image.copy()
        groups = c["overlays"]
        if groups["search"] and search["enabled"]:
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (210, 180, 30), 2)
        if groups["regions"]:
            for o in regions:
                x, y, bw, bh = o.box
                cv2.rectangle(
                    overlay, (x, y), (x + bw - 1, y + bh - 1), (180, 180, 180), 1
                )
        if groups["discarded"]:
            for o in rejected:
                x, y, bw, bh = o.box
                cv2.rectangle(
                    overlay, (x, y), (x + bw - 1, y + bh - 1), (130, 130, 130), 1
                )
        if groups["objects"]:
            for o in objects:
                x, y, bw, bh = o.box
                color = PALETTE[o.color]
                cv2.rectangle(overlay, (x, y), (x + bw - 1, y + bh - 1), color, 2)
                cv2.circle(overlay, tuple(round(v) for v in o.centroid), 3, color, -1)
                cv2.putText(
                    overlay,
                    f"{o.color} #{o.track_id}"
                    + (" confirmado" if o.confirmed else " candidato"),
                    (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        if groups["target"] and target:
            cv2.circle(
                overlay, tuple(round(v) for v in target.centroid), 12, (0, 235, 255), 2
            )
        if groups["axis"]:
            cv2.line(overlay, (w // 2, 0), (w // 2, h - 1), (150, 150, 150), 1)
        if groups["roi"]:
            x, y, rw, rh = c["grip_roi"]
            cv2.rectangle(
                overlay,
                (int(x * w), int(y * h)),
                (min(w - 1, int((x + rw) * w)), min(h - 1, int((y + rh) * h))),
                (100, 185, 215),
                1,
            )
        if groups["markers"]:
            for m in markers:
                pts = np.array(m.corners, np.int32)
                cv2.polylines(overlay, [pts], True, (210, 90, 170), 2)
                text = f'ID {m.id} {m.station or "desconocido"}'
                tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
                location = (
                    max(0, min(w - tw - 2, int(pts[0, 0]))),
                    max(th + 2, int(pts[0, 1]) - 4),
                )
                cv2.putText(
                    overlay,
                    text,
                    location,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (160, 60, 155),
                    1,
                    cv2.LINE_AA,
                )
        observation = Observation(
            frame_id=frame.id,
            color=target.color if target else None,
            alignment_error=target.error_x if target else None,
            proximity=target.apparent_size if target else None,
            stage="Solo percepción; autonomía bloqueada",
            generation=frame.generation,
            received_at=frame.received_at,
            dimensions=(w, h),
            transform=copy.deepcopy(c),
            processing_ms=(time.perf_counter() - started) * 1000,
            objects=tuple(objects),
            markers=tuple(markers),
            target=target,
            tracking_state=state,
            track_id=target.track_id if target else None,
        )
        return Result(
            frame,
            observation,
            normalized,
            image,
            masks,
            overlay,
            tuple(rejected),
            tuple(regions),
        )


class PerceptionRobusta(Perception):
    """Detector alternativo agnóstico al color con propuesta cromática + ``lab_seg_kmeans``."""

    def __init__(self, config, robust_params: RobustDetectorParams | None = None, calibration=None):
        super().__init__(config)
        self.robust_params = robust_params or RobustDetectorParams()
        self.calibration = calibration or default_prior_calibration()
        p = self.robust_params
        self.color_config = RobustColorConfig(
            space=p.color_space,
            seg_mode=p.color_seg_mode,
            min_score=p.color_min_score,
            min_margin=p.color_min_margin,
        )

    def _propose_mask(self, hsv, lab, roi_mask):
        p = self.robust_params
        c = self.config
        valid = chromatic_mask(
            hsv,
            s_min=p.s_min,
            v_min=p.v_min,
            v_spec=p.v_spec,
            s_spec=p.s_spec,
        )
        ab = lab[:, :, 1:3].astype(np.float32) - 128.0
        roi_bool = roi_mask > 0
        # Sustracción de tinte de fondo en Lab (submuestreada para velocidad):
        # neutraliza luz fría/cálida y fondos azulados uniformes en la propuesta.
        roi_ab = ab[::4, ::4][roi_bool[::4, ::4]]
        if roi_ab.size > 0:
            bg_a = float(np.median(roi_ab[:, 0]))
            bg_b = float(np.median(roi_ab[:, 1]))
            ab_rel = np.empty_like(ab)
            ab_rel[:, :, 0] = ab[:, :, 0] - bg_a
            ab_rel[:, :, 1] = ab[:, :, 1] - bg_b
            chroma = np.hypot(ab_rel[:, :, 0], ab_rel[:, :, 1])
        else:
            chroma = np.hypot(ab[:, :, 0], ab[:, :, 1])
        s_norm = hsv[:, :, 1].astype(np.float32) * (1.0 / 255.0)
        c_norm = np.clip(chroma * (1.0 / 60.0), 0.0, 1.0)
        score = np.clip((0.35 * s_norm + 0.65 * c_norm) * 255.0, 0.0, 255.0).astype(np.uint8)
        roi_scores = score[roi_bool]
        if roi_scores.size > 0 and float(np.std(roi_scores)) >= 5.0:
            otsu_t, _ = cv2.threshold(
                roi_scores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            blended = int(round(p.otsu_weight * float(otsu_t) + (1.0 - p.otsu_weight) * p.score_floor))
            thresh = max(p.score_floor, min(p.otsu_cap, blended))
        else:
            thresh = p.score_floor
        proposal = ((score >= thresh) & valid & (chroma >= p.chroma_min) & roi_bool).astype(
            np.uint8
        ) * 255
        for operation, size in (
            (cv2.MORPH_OPEN, c["open_kernel"]),
            (cv2.MORPH_CLOSE, c["close_kernel"]),
        ):
            proposal = cv2.morphologyEx(
                proposal, operation, np.ones((size, size), np.uint8)
            )
        return cv2.bitwise_and(proposal, roi_mask)

    def _estimate_candidate_color(self, image, box):
        p = self.robust_params
        h, w = image.shape[:2]
        bx, by, bw, bh = box
        pad = int(round(p.crop_pad * max(bw, bh)))
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w, bx + bw + pad)
        y1 = min(h, by + bh + pad)
        crop = image[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if max(ch, cw) > p.max_crop_side:
            scale = p.max_crop_side / float(max(ch, cw))
            crop = cv2.resize(
                crop,
                (max(4, int(round(cw * scale))), max(4, int(round(ch * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        return estimate_color(
            crop, calibration=self.calibration, config=self.color_config
        )

    def process(self, frame):
        started = time.perf_counter()
        c = self.config
        if self.generation != frame.generation:
            self.tracker = Tracker()
            self.generation = frame.generation
        normalized = normalize(frame.image, c)
        image = digital(normalized, c["digital"])
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        masks = {col: np.zeros((h, w), np.uint8) for col in ALL_COLORS}
        objects, rejected, regions = [], [], []
        enabled_colors = set(c.get("enabled_colors", ALL_COLORS))

        search = c["search_roi"]
        rect = search["rect"] if search["enabled"] else [0.0, 0.0, 1.0, 1.0]
        sx, sy, sw, sh = rect
        x0, y0 = int(sx * w), int(sy * h)
        x1, y1 = min(w, int((sx + sw) * w)), min(h, int((sy + sh) * h))
        roi_mask = np.zeros((h, w), np.uint8)
        roi_mask[y0:y1, x0:x1] = 255

        rej = c.get("reject") or {}
        rej_enabled = bool(rej.get("enabled"))
        if rej_enabled and rej.get("exclude_roi_enabled"):
            ex, ey, ew, eh = rej["exclude_roi"]
            ex0, ey0 = int(ex * w), int(ey * h)
            ex1, ey1 = min(w, int((ex + ew) * w)), min(h, int((ey + eh) * h))
            roi_mask[ey0:ey1, ex0:ex1] = 0

        proposal = self._propose_mask(hsv, lab, roi_mask)
        contours, _ = cv2.findContours(
            proposal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        f = c["filters"]
        crop_refine_cfg = c.get("crop_refine")

        for contour in contours:
            area = cv2.contourArea(contour)
            moments = cv2.moments(contour)
            if not moments["m00"]:
                continue
            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            box = cv2.boundingRect(contour)
            bx, by, bw, bh = box
            stencil = np.zeros((bh, bw), np.uint8)
            local = contour - np.array([[[bx, by]]])
            cv2.drawContours(stencil, [local], -1, 255, -1)

            position = (x / max(1, w - 1), y / max(1, h - 1))
            solidity = min(1.0, area / max(1, cv2.contourArea(cv2.convexHull(contour))))
            extent = area / (bw * bh)

            reason = []
            area_bad = (
                not c["min_area"] <= area <= c["max_area_ratio"] * w * h
                or area / (w * h) < f["min_area_ratio"]
            )
            if area_bad:
                reason.append("Área fuera del perfil")
            if bw < f["min_width"] or bh < f["min_height"]:
                reason.append("Dimensiones insuficientes")
            if not f["aspect_min"] <= bw / bh <= f["aspect_max"]:
                reason.append("Relación de aspecto")

            if area < c["min_area"]:
                # Evita ejecutar k-means sobre ruido diminuto
                color = "incierto"
                fill = 0.0
            else:
                cres = self._estimate_candidate_color(image, box)
                fill = float(cres.valid_fraction)
                if cres.color is not None:
                    if cres.color not in enabled_colors:
                        continue
                    color = cres.color
                    cv2.drawContours(masks[color], [contour], -1, 255, -1)
                else:
                    color = "incierto"
                    if cres.abstention_reason == "ambiguo":
                        reason.append("Color ambiguo entre categorías")
                    else:
                        reason.append(f"Sin opinión de color ({cres.reason})")

            if (
                solidity < f["solidity_min"]
                or extent < f["extent_min"]
                or fill < f["fill_min"]
            ):
                reason.append("Solidez/extensión/proporción de color")
            if f["reject_border"] and (
                bx <= x0 or by <= y0 or bx + bw >= x1 or by + bh >= y1
            ):
                reason.append("Contacto con borde de búsqueda")
            if rej_enabled:
                reason.extend(
                    _apply_reject_filters(
                        c,
                        color,
                        box,
                        (x, y),
                        area,
                        stencil,
                        hsv,
                        lab,
                        (x0, y0, x1, y1),
                        (h, w),
                    )
                )
            final_box = (
                _refine_box(
                    box,
                    stencil,
                    masks.get(color),
                    (h, w),
                    crop_refine_cfg,
                )
                if not reason
                and crop_refine_cfg
                and crop_refine_cfg.get("enabled")
                else box
            )
            o = ObjectDetection(
                color,
                final_box,
                (x, y),
                area,
                area / (w * h),
                position,
                2 * position[0] - 1,
                (area / (w * h)) ** 0.5,
                solidity,
                valid=not reason,
                reason="; ".join(reason),
                extent=extent,
                fill_ratio=fill,
            )
            regions.append(o)
            (rejected if reason else objects).append(o)

        masks["combinada"] = cv2.bitwise_or(
            cv2.bitwise_or(masks["rojo"], masks["verde"]), masks["azul"]
        )
        return self._finish_frame(
            frame,
            started,
            normalized,
            image,
            masks,
            objects,
            rejected,
            regions,
            search,
            (x0, y0, x1, y1),
        )


def create_perception(config, robust_params: RobustDetectorParams | None = None, calibration=None):
    """Fábrica según ``vision.detector``: ``hsv_rangos`` (defecto) o ``robusto``."""
    detector = (config or {}).get("detector", "hsv_rangos")
    if detector == "robusto":
        return PerceptionRobusta(
            config, robust_params=robust_params, calibration=calibration
        )
    if detector == "hsv_rangos":
        return Perception(config)
    raise ValueError(f"Detector de percepción desconocido: {detector!r}")
