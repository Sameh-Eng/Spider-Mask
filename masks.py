"""Procedural RGBA character masks and face-landmark affine overlay engine."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
from mediapipe.tasks.python.components.containers import landmark as landmark_module
import numpy as np

CANVAS_W = 800
CANVAS_H = 960
CENTER_X = CANVAS_W // 2

# Canonical anchor coordinates on the (800 x 960) canvas matching MediaPipe Face Mesh:
# [left_eye_center, right_eye_center, forehead_10, chin_152,
#  left_cheek_234, right_cheek_454, left_jaw_172, right_jaw_397]
CANONICAL_FACE_ANCHORS = np.array(
    [
        [286.0, 430.0],  # image-left eye center (midpoint of 33, 133)
        [514.0, 430.0],  # image-right eye center (midpoint of 362, 263)
        [400.0, 205.0],  # upper forehead (10)
        [400.0, 835.0],  # chin bottom (152)
        [148.0, 468.0],  # image-left cheek/temple (234)
        [652.0, 468.0],  # image-right cheek/temple (454)
        [196.0, 695.0],  # image-left jaw angle (172)
        [604.0, 695.0],  # image-right jaw angle (397)
    ],
    dtype=np.float32,
)

ANCHOR_WEIGHTS = np.array(
    [3.0, 3.0, 1.6, 1.6, 1.3, 1.3, 1.1, 1.1],
    dtype=np.float32,
)


def _subdivide_closed_polygon(points: np.ndarray, iterations: int = 4) -> np.ndarray:
    """Smooth a closed 2D control polygon using Chaikin corner-cutting."""
    pts = points.astype(np.float32)
    for _ in range(iterations):
        nxt = np.roll(pts, -1, axis=0)
        q = 0.75 * pts + 0.25 * nxt
        r = 0.25 * pts + 0.75 * nxt
        pts = np.empty((len(pts) * 2, 2), dtype=np.float32)
        pts[0::2] = q
        pts[1::2] = r
    return np.round(pts).astype(np.int32)


def _head_contour(width_scale: float = 1.0, jaw_scale: float = 1.0) -> np.ndarray:
    """Generate a smooth symmetric full-head contour polygon on the canonical canvas."""
    left_half = [
        (400.0, 40.0),
        (292.0, 54.0),
        (196.0, 112.0),
        (132.0, 215.0),
        (108.0, 348.0),
        (114.0, 468.0),
        (134.0, 588.0),
        (170.0, 704.0),
        (240.0, 804.0),
        (328.0, 856.0),
        (400.0, 870.0),
    ]
    right_half = [(800.0 - x, y) for x, y in reversed(left_half[1:-1])]
    raw = np.array(left_half + right_half, dtype=np.float32)

    dx = raw[:, 0] - CENTER_X
    jaw_factor = np.clip((raw[:, 1] - 450.0) / 380.0, 0.0, 1.0)
    scale = width_scale * (1.0 - jaw_factor) + (width_scale * jaw_scale) * jaw_factor
    raw[:, 0] = CENTER_X + dx * scale
    return _subdivide_closed_polygon(raw, iterations=4)


def _feathered_head_alpha(
    contour: np.ndarray,
    max_alpha: float = 0.94,
    feather_sigma: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (hard_mask_u8, feathered_alpha_f32_0_to_1) for a head contour."""
    hard = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    cv2.fillPoly(hard, [contour], 255, lineType=cv2.LINE_AA)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    eroded = cv2.erode(hard, kernel, iterations=1)
    soft = cv2.GaussianBlur(eroded.astype(np.float32) / 255.0, (0, 0), feather_sigma)
    alpha = np.clip(soft * max_alpha, 0.0, max_alpha)
    return hard, alpha


def _lighting_map(
    light_cx: float = 400.0,
    light_cy: float = 370.0,
    rx: float = 290.0,
    ry: float = 410.0,
) -> np.ndarray:
    """Create a smooth 3D ellipsoid shading field in [0.0, 1.0]."""
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    nx = (xx - light_cx) / rx
    ny = (yy - light_cy) / ry
    r2 = np.clip(nx * nx + ny * ny, 0.0, 1.35)
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r2, 1.0)))
    # Directional key light slightly from upper-front
    light = 0.72 * nz + 0.20 * np.clip(-ny + 0.25, -0.5, 1.0) + 0.12
    return np.clip(light, 0.18, 1.08)


def _mirror_points(pts_left: Sequence[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Return smoothed (left_poly, right_poly) mirrored across CENTER_X."""
    left_arr = np.array(pts_left, dtype=np.float32)
    right_arr = left_arr.copy()
    right_arr[:, 0] = CANVAS_W - right_arr[:, 0]
    return (
        _subdivide_closed_polygon(left_arr, iterations=3),
        _subdivide_closed_polygon(right_arr, iterations=3),
    )


def _quadratic_bezier(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    steps: int = 24,
) -> np.ndarray:
    """Sample a 2D quadratic Bezier curve as int32 polyline points."""
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    pts = (1.0 - t) ** 2 * p0 + 2.0 * (1.0 - t) * t * p1 + t**2 * p2
    return np.round(pts).astype(np.int32)


def build_spiderman_mask() -> np.ndarray:
    """Generate an 800x960 BGRA Spider-Man mask with black webs and white-outlined black lenses."""
    contour = _head_contour(width_scale=1.0, jaw_scale=0.98)
    hard_mask, alpha = _feathered_head_alpha(contour, max_alpha=0.94, feather_sigma=10.5)
    shade = _lighting_map(light_cx=400.0, light_cy=360.0, rx=280.0, ry=400.0)

    # Subtle spandex micro-weave texture
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    weave = (
        np.sin((xx + yy) * 0.55) * np.sin((xx - yy) * 0.55) * 6.0
    ).astype(np.float32)

    bgr = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float32)
    bgr[:, :, 2] = np.clip(95.0 + 150.0 * shade + weave, 0.0, 255.0)  # Red
    bgr[:, :, 1] = np.clip(10.0 + 34.0 * (shade**1.6) + weave * 0.4, 0.0, 255.0)  # Green
    bgr[:, :, 0] = np.clip(16.0 + 42.0 * (shade**1.5) + weave * 0.4, 0.0, 255.0)  # Blue
    canvas = bgr.astype(np.uint8)

    # Draw black spiderweb pattern radiating from nose bridge
    web_layer = canvas.copy()
    hub = np.array([400.0, 462.0], dtype=np.float32)
    num_spokes = 16
    angles = np.linspace(0.0, 2.0 * np.pi, num_spokes, endpoint=False) - np.pi / 2.0
    max_r = 520.0

    for ang in angles:
        direction = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
        end_pt = hub + direction * max_r
        # Slight organic curve on non-vertical spokes
        perp = np.array([-direction[1], direction[0]], dtype=np.float32)
        ctrl = hub + direction * (max_r * 0.5) + perp * (np.sin(ang * 2.0) * 8.0)
        curve = _quadratic_bezier(hub, ctrl, end_pt, steps=32)
        cv2.polylines(web_layer, [curve], False, (18, 18, 22), 4, cv2.LINE_AA)
        cv2.polylines(web_layer, [curve + np.array([1, 0])], False, (55, 50, 65), 1, cv2.LINE_AA)

    ring_radii = [56.0, 110.0, 168.0, 232.0, 300.0, 372.0, 448.0]
    for r in ring_radii:
        for i in range(num_spokes):
            a1 = angles[i]
            a2 = angles[(i + 1) % num_spokes]
            if a2 < a1:
                a2 += 2.0 * np.pi
            amid = 0.5 * (a1 + a2)
            # Elliptical vertical stretch to match head aspect ratio
            p0 = hub + np.array([np.cos(a1) * r * 0.92, np.sin(a1) * r * 1.06], dtype=np.float32)
            p2 = hub + np.array([np.cos(a2) * r * 0.92, np.sin(a2) * r * 1.06], dtype=np.float32)
            # Scalloped inward dip characteristic of spiderwebs
            dip_r = r * 0.90
            p1 = hub + np.array(
                [np.cos(amid) * dip_r * 0.92, np.sin(amid) * dip_r * 1.06],
                dtype=np.float32,
            )
            arc = _quadratic_bezier(p0, p1, p2, steps=18)
            cv2.polylines(web_layer, [arc], False, (18, 18, 22), 4, cv2.LINE_AA)

    canvas = np.where(hard_mask[:, :, None] > 0, web_layer, 0)

    # Iconic upturned Spider-Man lenses: outer dark bezel + bold white outline + glossy black lens
    outer_lens_pts = [
        (362.0, 462.0),  # inner nasal corner
        (322.0, 396.0),
        (246.0, 352.0),
        (174.0, 350.0),  # swept-up outer temple tip
        (184.0, 428.0),
        (232.0, 484.0),
        (306.0, 494.0),
    ]
    left_outer, right_outer = _mirror_points(outer_lens_pts)

    # Subtle drop shadow beneath lenses
    shadow = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    cv2.fillPoly(shadow, [left_outer + [0, 5], right_outer + [0, 5]], 1.0, cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 6.0)
    canvas = (canvas.astype(np.float32) * (1.0 - 0.45 * shadow[:, :, None])).astype(np.uint8)

    for poly in (left_outer, right_outer):
        # 1) Thin dark mechanical rim separating lens from red mask
        cv2.fillPoly(canvas, [poly], (16, 16, 20), cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, (12, 12, 16), 8, cv2.LINE_AA)

        # 2) Bold bright white outline band
        center = poly.mean(axis=0)
        white_poly = np.round(center + (poly - center) * 0.92).astype(np.int32)
        cv2.fillPoly(canvas, [white_poly], (248, 248, 252), cv2.LINE_AA)

        # 3) Inner black eye lens
        black_poly = np.round(center + (poly - center) * 0.70).astype(np.int32)
        cv2.fillPoly(canvas, [black_poly], (18, 20, 25), cv2.LINE_AA)
        cv2.polylines(canvas, [black_poly], True, (220, 224, 232), 2, cv2.LINE_AA)

        # 4) Crisp glossy white specular reflection streak inside black lens
        glint_a = np.round(center + np.array([-32, -20])).astype(np.int32)
        glint_b = np.round(center + np.array([18, -32])).astype(np.int32)
        cv2.line(canvas, tuple(glint_a), tuple(glint_b), (185, 195, 205), 4, cv2.LINE_AA)

    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def build_venom_mask() -> np.ndarray:
    """Generate an 800x960 BGRA Venom mask with jagged white eyes, fangs, and tongue."""
    contour = _head_contour(width_scale=1.05, jaw_scale=1.06)
    hard_mask, alpha = _feathered_head_alpha(contour, max_alpha=0.95, feather_sigma=10.5)
    shade = _lighting_map(light_cx=400.0, light_cy=330.0, rx=300.0, ry=420.0)

    # Glossy obsidian symbiote skin with cool specular highlights
    spec = np.power(np.clip(shade, 0.0, 1.0), 4.2)
    bgr = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float32)
    bgr[:, :, 0] = 14.0 + 28.0 * shade + 68.0 * spec  # Blue-tinted sheen
    bgr[:, :, 1] = 12.0 + 24.0 * shade + 56.0 * spec  # Green
    bgr[:, :, 2] = 13.0 + 22.0 * shade + 48.0 * spec  # Red
    canvas = np.clip(bgr, 0.0, 255.0).astype(np.uint8)

    # Organic glossy symbiote brow & cheek sheen arcs
    vein_layer = canvas.copy()
    brow_sheen_l = _quadratic_bezier(
        np.array([378.0, 420.0], dtype=np.float32),
        np.array([280.0, 305.0], dtype=np.float32),
        np.array([175.0, 215.0], dtype=np.float32),
        steps=28,
    )
    brow_sheen_r = brow_sheen_l.copy()
    brow_sheen_r[:, 0] = CANVAS_W - brow_sheen_r[:, 0]
    cv2.polylines(vein_layer, [brow_sheen_l, brow_sheen_r], False, (58, 52, 46), 3, cv2.LINE_AA)
    vein_layer = cv2.GaussianBlur(vein_layer, (0, 0), 1.5)
    canvas = np.where(hard_mask[:, :, None] > 0, vein_layer, 0)

    # Large jagged swept-back white symbiote eyes
    venom_eye_left = np.array(
        [
            [374, 476],  # sharp inner point near nose bridge
            [344, 430],
            [316, 396],
            [298, 408],  # jagged spike 1
            [268, 355],
            [248, 368],  # jagged spike 2
            [205, 304],
            [188, 320],  # jagged spike 3
            [154, 244],  # high swept-back outer temple spike
            [164, 332],
            [152, 344],  # outer serration
            [176, 405],
            [218, 458],
            [274, 484],
            [332, 486],
        ],
        dtype=np.int32,
    )
    venom_eye_right = venom_eye_left.copy()
    venom_eye_right[:, 0] = CANVAS_W - venom_eye_right[:, 0]

    for eye_poly in (venom_eye_left, venom_eye_right):
        cv2.fillPoly(canvas, [eye_poly], (232, 236, 240), cv2.LINE_AA)
        center = eye_poly.mean(axis=0)
        inner_bright = np.round(center + (eye_poly - center) * 0.84).astype(np.int32)
        cv2.fillPoly(canvas, [inner_bright], (252, 253, 255), cv2.LINE_AA)
        cv2.polylines(canvas, [eye_poly], True, (10, 10, 14), 4, cv2.LINE_AA)

    # Wide sinister upturned symbiote maw
    mouth_pts = np.array(
        [
            [178, 558],  # high upturned left corner
            [250, 612],
            [328, 636],
            [400, 642],  # upper lip center
            [472, 636],
            [550, 612],
            [622, 558],  # high upturned right corner
            [596, 668],
            [534, 758],
            [465, 804],
            [400, 816],  # lower jaw center
            [335, 804],
            [266, 758],
            [204, 668],
        ],
        dtype=np.float32,
    )
    mouth_poly = _subdivide_closed_polygon(mouth_pts, iterations=3)

    extra_alpha = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    cv2.fillPoly(canvas, [mouth_poly], (22, 12, 58), cv2.LINE_AA)
    cv2.polylines(canvas, [mouth_poly], True, (48, 28, 125), 9, cv2.LINE_AA)
    cv2.polylines(canvas, [mouth_poly], True, (12, 12, 16), 4, cv2.LINE_AA)
    cv2.fillPoly(extra_alpha, [mouth_poly], 0.96, cv2.LINE_AA)

    # Upper & lower rows of razor-sharp fangs
    upper_xs = np.linspace(206.0, 594.0, 13)
    for idx, tx in enumerate(upper_xs):
        norm = abs(tx - 400.0) / 200.0
        base_y = 642.0 - 72.0 * (norm**1.65)
        fang_len = 56.0 + 22.0 * np.sin(norm * np.pi) + (8.0 if idx in (2, 10) else 0.0)
        half_w = 13.5 - 3.5 * norm
        inward = (400.0 - tx) * 0.06
        fang = np.array(
            [
                [tx - half_w, base_y - 4.0],
                [tx + half_w, base_y - 4.0],
                [tx + inward, base_y + fang_len],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [fang], (215, 232, 244), cv2.LINE_AA)
        tip_highlight = np.array(
            [
                [tx - half_w * 0.45, base_y + fang_len * 0.28],
                [tx + half_w * 0.45, base_y + fang_len * 0.28],
                [tx + inward, base_y + fang_len],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [tip_highlight], (248, 252, 255), cv2.LINE_AA)
        cv2.polylines(canvas, [fang], True, (35, 30, 55), 2, cv2.LINE_AA)

    lower_xs = np.linspace(226.0, 574.0, 11)
    for tx in lower_xs:
        norm = abs(tx - 400.0) / 185.0
        base_y = 812.0 - 135.0 * (norm**1.75)
        fang_len = 46.0 + 16.0 * (1.0 - norm * 0.4)
        half_w = 12.0 - 3.0 * norm
        inward = (400.0 - tx) * 0.05
        fang = np.array(
            [
                [tx - half_w, base_y + 4.0],
                [tx + half_w, base_y + 4.0],
                [tx + inward, base_y - fang_len],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [fang], (210, 228, 240), cv2.LINE_AA)
        cv2.polylines(canvas, [fang], True, (35, 30, 55), 2, cv2.LINE_AA)

    # Long sinuous crimson tongue curling out of the lower jaw
    tongue_pts = np.array(
        [
            [352, 726],
            [400, 718],
            [448, 728],
            [464, 788],
            [468, 855],
            [444, 918],
            [412, 944],  # pointed tongue tip extending past chin
            [392, 912],
            [388, 858],
            [366, 795],
        ],
        dtype=np.float32,
    )
    tongue_poly = _subdivide_closed_polygon(tongue_pts, iterations=3)
    tongue_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    cv2.fillPoly(tongue_mask, [tongue_poly], 1.0, cv2.LINE_AA)
    tongue_mask_soft = cv2.GaussianBlur(tongue_mask, (0, 0), 1.6)

    cv2.fillPoly(canvas, [tongue_poly], (82, 58, 218), cv2.LINE_AA)
    inner_tongue = np.round(
        tongue_poly.mean(axis=0) + (tongue_poly - tongue_poly.mean(axis=0)) * 0.72
    ).astype(np.int32)
    cv2.fillPoly(canvas, [inner_tongue], (105, 82, 238), cv2.LINE_AA)
    cv2.polylines(canvas, [tongue_poly], True, (38, 20, 115), 3, cv2.LINE_AA)

    # Central tongue groove & wet specular shine
    groove = _quadratic_bezier(
        np.array([402.0, 726.0], dtype=np.float32),
        np.array([432.0, 825.0], dtype=np.float32),
        np.array([414.0, 926.0], dtype=np.float32),
        steps=24,
    )
    cv2.polylines(canvas, [groove], False, (45, 24, 135), 4, cv2.LINE_AA)
    shine = _quadratic_bezier(
        np.array([424.0, 748.0], dtype=np.float32),
        np.array([448.0, 828.0], dtype=np.float32),
        np.array([430.0, 902.0], dtype=np.float32),
        steps=20,
    )
    cv2.polylines(canvas, [shine], False, (195, 185, 250), 4, cv2.LINE_AA)

    combined_alpha = np.clip(np.maximum(alpha, np.maximum(extra_alpha * alpha, tongue_mask_soft * 0.96)), 0.0, 0.96)
    bgra = np.dstack([canvas, np.round(combined_alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def build_deadpool_mask() -> np.ndarray:
    """Generate an 800x960 BGRA Deadpool mask with black patches and expressive white eyes."""
    contour = _head_contour(width_scale=1.0, jaw_scale=0.97)
    hard_mask, alpha = _feathered_head_alpha(contour, max_alpha=0.94, feather_sigma=10.5)
    shade = _lighting_map(light_cx=400.0, light_cy=365.0, rx=285.0, ry=405.0)

    # Tactical matte crimson fabric with subtle cordura texture
    rng = np.random.default_rng(7)
    grain = rng.normal(0.0, 3.2, size=(CANVAS_H, CANVAS_W)).astype(np.float32)

    bgr = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float32)
    bgr[:, :, 2] = np.clip(62.0 + 142.0 * shade + grain, 0.0, 255.0)  # Deep tactical crimson
    bgr[:, :, 1] = np.clip(12.0 + 26.0 * (shade**1.7) + grain * 0.4, 0.0, 255.0)
    bgr[:, :, 0] = np.clip(16.0 + 30.0 * (shade**1.6) + grain * 0.4, 0.0, 255.0)
    canvas = bgr.astype(np.uint8)

    detail_layer = canvas.copy()

    # Black tactical side trim along outer temples/jaw for classic red-and-black look
    side_trim_left = [
        (146.0, 330.0),
        (172.0, 445.0),
        (188.0, 585.0),
        (228.0, 725.0),
        (170.0, 720.0),
        (124.0, 560.0),
        (116.0, 400.0),
    ]
    trim_l, trim_r = _mirror_points(side_trim_left)
    cv2.fillPoly(detail_layer, [trim_l, trim_r], (24, 24, 28), cv2.LINE_AA)
    cv2.polylines(detail_layer, [trim_l, trim_r], True, (48, 48, 56), 2, cv2.LINE_AA)

    # Center vertical hood seam running from crown to chin
    cv2.line(detail_layer, (399, 42), (399, 866), (25, 16, 95), 3, cv2.LINE_AA)
    cv2.line(detail_layer, (402, 42), (402, 866), (68, 52, 215), 1, cv2.LINE_AA)

    # Iconic oversized black leather eye patches
    patch_pts_left = [
        (360.0, 425.0),  # inner bridge edge
        (344.0, 326.0),  # upper inner brow
        (282.0, 290.0),  # top arch
        (212.0, 328.0),  # upper outer temple
        (194.0, 432.0),  # outer cheek
        (218.0, 542.0),  # lower outer cheek
        (284.0, 568.0),  # bottom arch
        (344.0, 520.0),  # lower inner nose side
    ]
    patch_l, patch_r = _mirror_points(patch_pts_left)

    for patch in (patch_l, patch_r):
        cv2.fillPoly(detail_layer, [patch], (22, 22, 26), cv2.LINE_AA)
        center = patch.mean(axis=0)
        inner_patch = np.round(center + (patch - center) * 0.93).astype(np.int32)
        cv2.fillPoly(detail_layer, [inner_patch], (28, 28, 34), cv2.LINE_AA)
        cv2.polylines(detail_layer, [patch], True, (12, 12, 15), 5, cv2.LINE_AA)
        cv2.polylines(detail_layer, [inner_patch], True, (52, 52, 60), 2, cv2.LINE_AA)

    # Expressive white Deadpool eye patches (signature asymmetric smirk/squint!)
    # Image-left eye: narrowed determined furrow
    eye_left_pts = np.array(
        [
            [334.0, 444.0],
            [292.0, 418.0],
            [236.0, 404.0],
            [226.0, 434.0],
            [258.0, 462.0],
            [308.0, 464.0],
        ],
        dtype=np.float32,
    )
    # Image-right eye: raised expressive arch
    eye_right_pts = np.array(
        [
            [466.0, 440.0],
            [498.0, 396.0],
            [558.0, 388.0],
            [576.0, 428.0],
            [544.0, 464.0],
            [490.0, 462.0],
        ],
        dtype=np.float32,
    )
    eye_l = _subdivide_closed_polygon(eye_left_pts, iterations=3)
    eye_r = _subdivide_closed_polygon(eye_right_pts, iterations=3)

    for eye_poly in (eye_l, eye_r):
        # Soft white glow on surrounding black leather
        cv2.polylines(detail_layer, [eye_poly], True, (75, 75, 82), 8, cv2.LINE_AA)
        cv2.fillPoly(detail_layer, [eye_poly], (248, 249, 252), cv2.LINE_AA)
        cv2.polylines(detail_layer, [eye_poly], True, (14, 14, 18), 3, cv2.LINE_AA)

    canvas = np.where(hard_mask[:, :, None] > 0, detail_layer, 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def extract_face_anchors(
    face_landmarks: Sequence[landmark_module.NormalizedLandmark],
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    """Extract the 8 target 2D pixel anchors matching CANONICAL_FACE_ANCHORS."""
    if len(face_landmarks) < 468:
        return None

    def pt(idx: int) -> np.ndarray:
        lm = face_landmarks[idx]
        return np.array([lm.x * frame_width, lm.y * frame_height], dtype=np.float32)

    left_eye = 0.5 * (pt(33) + pt(133))
    right_eye = 0.5 * (pt(362) + pt(263))

    return np.stack(
        [
            left_eye,
            right_eye,
            pt(10),
            pt(152),
            pt(234),
            pt(454),
            pt(172),
            pt(397),
        ],
        axis=0,
    )


def compute_face_affine(
    dst_anchors: np.ndarray,
    src_anchors: np.ndarray = CANONICAL_FACE_ANCHORS,
    weights: np.ndarray = ANCHOR_WEIGHTS,
) -> np.ndarray:
    """Solve deterministic weighted least-squares 2x3 affine matrix mapping src -> dst."""
    ones = np.ones((len(src_anchors), 1), dtype=np.float32)
    design = np.hstack([src_anchors, ones])  # (N, 3)
    w_sqrt = np.sqrt(weights)[:, None]
    a_weighted = design * w_sqrt
    b_weighted = dst_anchors * w_sqrt
    params, _, _, _ = np.linalg.lstsq(a_weighted, b_weighted, rcond=None)
    return params.T.astype(np.float32)  # (2, 3)


def overlay_warped_mask(
    frame: np.ndarray,
    mask_bgra: np.ndarray,
    affine_2x3: np.ndarray,
    opacity: float = 1.0,
) -> None:
    """Warp mask_bgra into the face ROI on frame and alpha-blend smoothly in place."""
    if opacity <= 0.005:
        return

    frame_h, frame_w = frame.shape[:2]
    mask_h, mask_w = mask_bgra.shape[:2]

    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(mask_w), 0.0, 1.0],
            [float(mask_w), float(mask_h), 1.0],
            [0.0, float(mask_h), 1.0],
        ],
        dtype=np.float32,
    )
    proj = corners @ affine_2x3.T  # (4, 2)

    x1 = max(0, int(np.floor(proj[:, 0].min())) - 2)
    y1 = max(0, int(np.floor(proj[:, 1].min())) - 2)
    x2 = min(frame_w, int(np.ceil(proj[:, 0].max())) + 2)
    y2 = min(frame_h, int(np.ceil(proj[:, 1].max())) + 2)

    if x2 <= x1 or y2 <= y1:
        return

    roi_affine = affine_2x3.copy()
    roi_affine[0, 2] -= float(x1)
    roi_affine[1, 2] -= float(y1)

    warped = cv2.warpAffine(
        mask_bgra,
        roi_affine,
        (x2 - x1, y2 - y1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0) * float(np.clip(opacity, 0.0, 1.0))
    roi = frame[y1:y2, x1:x2]
    blended = warped[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[y1:y2, x1:x2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
