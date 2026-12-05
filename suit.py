"""Articulated Spider-Man suit textures and real-time MediaPipe Pose overlay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
from mediapipe.tasks.python.components.containers import landmark as landmark_module
import numpy as np

# MediaPipe PoseLandmark indices
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


@dataclass(frozen=True)
class SpiderSuitAssets:
    """Pre-rendered BGRA textures for real-time articulated suit compositing."""

    torso: np.ndarray  # (720, 600, 4)
    pelvis: np.ndarray  # (280, 520, 4)
    neck: np.ndarray  # (220, 260, 4)
    upper_arm: np.ndarray  # (460, 240, 4) — outer red webbed strip on left (x < W*0.58)
    forearm: np.ndarray  # (460, 220, 4) — full red webbed sleeve/glove
    thigh: np.ndarray  # (480, 260, 4) — royal blue muscular thigh
    shin_boot: np.ndarray  # (500, 240, 4) — blue upper calf + V-cut red webbed boot


def _quad_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, steps: int = 24) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    pts = (1.0 - t) ** 2 * p0 + 2.0 * (1.0 - t) * t * p1 + t**2 * p2
    return np.round(pts).astype(np.int32)


def _spandex_weave(h: int, w: int, scale: float = 0.52, amp: float = 5.5) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (np.sin((xx + yy) * scale) * np.sin((xx - yy) * scale) * amp).astype(np.float32)


def _red_fabric(shade: np.ndarray, weave: np.ndarray) -> np.ndarray:
    bgr = np.zeros((*shade.shape, 3), dtype=np.float32)
    bgr[:, :, 2] = np.clip(92.0 + 152.0 * shade + weave, 0.0, 255.0)
    bgr[:, :, 1] = np.clip(10.0 + 32.0 * (shade**1.6) + weave * 0.35, 0.0, 255.0)
    bgr[:, :, 0] = np.clip(16.0 + 40.0 * (shade**1.5) + weave * 0.35, 0.0, 255.0)
    return bgr.astype(np.uint8)


def _blue_fabric(shade: np.ndarray, weave: np.ndarray) -> np.ndarray:
    bgr = np.zeros((*shade.shape, 3), dtype=np.float32)
    bgr[:, :, 0] = np.clip(98.0 + 145.0 * shade + weave, 0.0, 255.0)  # Royal blue
    bgr[:, :, 1] = np.clip(28.0 + 68.0 * (shade**1.3) + weave * 0.45, 0.0, 255.0)
    bgr[:, :, 2] = np.clip(12.0 + 26.0 * (shade**1.6) + weave * 0.3, 0.0, 255.0)
    return bgr.astype(np.uint8)


def _capsule_alpha(
    h: int,
    w: int,
    top_r_frac: float = 0.44,
    bot_r_frac: float = 0.36,
    pad_y_frac: float = 0.12,
    max_alpha: float = 0.94,
    feather: float = 6.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a tapered rounded-cap limb silhouette + cylindrical 3D shade + soft alpha."""
    cx = w * 0.5
    y_top = h * pad_y_frac
    y_bot = h * (1.0 - pad_y_frac)
    r_top = w * top_r_frac
    r_bot = w * bot_r_frac

    hard = np.zeros((h, w), dtype=np.uint8)
    ys = np.linspace(y_top, y_bot, 40)
    ts = np.linspace(0.0, 1.0, 40)
    left_pts = []
    right_pts = []
    for y, t in zip(ys, ts):
        r = r_top * (1.0 - t) + r_bot * t
        left_pts.append([cx - r, y])
        right_pts.append([cx + r, y])

    poly = np.round(np.array(left_pts + right_pts[::-1], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(hard, [poly], 255, cv2.LINE_AA)
    cv2.circle(hard, (int(round(cx)), int(round(y_top))), int(round(r_top)), 255, -1, cv2.LINE_AA)
    cv2.circle(hard, (int(round(cx)), int(round(y_bot))), int(round(r_bot)), 255, -1, cv2.LINE_AA)

    eroded = cv2.erode(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    soft = cv2.GaussianBlur(eroded.astype(np.float32) / 255.0, (0, 0), feather)
    alpha = np.clip(soft * max_alpha, 0.0, max_alpha)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t_grid = np.clip((yy - y_top) / max(1.0, y_bot - y_top), 0.0, 1.0)
    r_grid = r_top * (1.0 - t_grid) + r_bot * t_grid
    nx = np.clip((xx - cx) / np.maximum(r_grid, 1.0), -1.0, 1.0)
    cyl_shade = np.clip(0.28 + 0.74 * np.sqrt(np.maximum(0.0, 1.0 - nx * nx)), 0.22, 1.04)
    return hard, alpha, cyl_shade


def _draw_sleeve_webs(
    canvas: np.ndarray,
    region_mask: np.ndarray,
    num_cols: int = 5,
    num_rings: int = 8,
) -> np.ndarray:
    """Draw curved spiderweb grid onto red limb areas masked by region_mask."""
    h, w = canvas.shape[:2]
    web = canvas.copy()
    xs = np.linspace(w * 0.08, w * 0.92, num_cols)
    for x in xs:
        p0 = np.array([x, 0.0], dtype=np.float32)
        p1 = np.array([w * 0.5 + (x - w * 0.5) * 0.86, h * 0.5], dtype=np.float32)
        p2 = np.array([w * 0.5 + (x - w * 0.5) * 0.76, float(h)], dtype=np.float32)
        cv2.polylines(web, [_quad_bezier(p0, p1, p2, 24)], False, (18, 18, 24), 3, cv2.LINE_AA)

    ys = np.linspace(h * 0.08, h * 0.92, num_rings)
    for y in ys:
        for i in range(len(xs) - 1):
            x0, x2 = xs[i], xs[i + 1]
            p0 = np.array([x0, y], dtype=np.float32)
            p1 = np.array([0.5 * (x0 + x2), y - h * 0.022], dtype=np.float32)
            p2 = np.array([x2, y], dtype=np.float32)
            cv2.polylines(web, [_quad_bezier(p0, p1, p2, 14)], False, (18, 18, 24), 3, cv2.LINE_AA)

    return np.where(region_mask[:, :, None] > 0, web, canvas)


def _draw_spider_emblem(canvas: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> None:
    """Draw the iconic angular black Spider-Man chest spider emblem."""
    color = (14, 14, 18)
    rim = (58, 52, 68)

    # Cephalothorax (upper body) and pointed abdomen (lower body)
    head_r_x, head_r_y = int(round(16 * scale)), int(round(19 * scale))
    cv2.ellipse(canvas, (cx, cy - int(round(20 * scale))), (head_r_x, head_r_y), 0, 0, 360, color, -1, cv2.LINE_AA)

    abdomen = np.array(
        [
            [cx, cy - int(round(4 * scale))],
            [cx - int(round(24 * scale)), cy + int(round(20 * scale))],
            [cx - int(round(16 * scale)), cy + int(round(52 * scale))],
            [cx, cy + int(round(74 * scale))],
            [cx + int(round(16 * scale)), cy + int(round(52 * scale))],
            [cx + int(round(24 * scale)), cy + int(round(20 * scale))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [abdomen], color, cv2.LINE_AA)
    cv2.polylines(canvas, [abdomen], True, rim, 1, cv2.LINE_AA)

    # Four pairs of sharp articulated spider legs (left side, mirrored to right)
    leg_templates = [
        # Upper front pair reaching high toward clavicles
        [(12, -22), (48, -56), (42, -118)],
        # Upper-mid pair
        [(15, -12), (66, -34), (72, -88)],
        # Lower-mid pair sweeping down
        [(16, 2), (68, 26), (64, 92)],
        # Back pair sweeping down along abs
        [(13, 14), (48, 54), (38, 126)],
    ]
    thickness = max(3, int(round(6 * scale)))
    tip_thickness = max(2, int(round(4 * scale)))

    for joints in leg_templates:
        for sign in (-1, 1):
            p0 = (cx + int(round(sign * joints[0][0] * scale)), cy + int(round(joints[0][1] * scale)))
            p1 = (cx + int(round(sign * joints[1][0] * scale)), cy + int(round(joints[1][1] * scale)))
            p2 = (cx + int(round(sign * joints[2][0] * scale)), cy + int(round(joints[2][1] * scale)))
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, color, tip_thickness, cv2.LINE_AA)


def _build_torso_texture() -> np.ndarray:
    """Build 600x720 BGRA Spider-Man red-and-blue torso with webs, belt, and spider emblem."""
    w, h = 600, 720
    cx = w // 2
    weave = _spandex_weave(h, w)

    # Tapered athletic superhero V-torso silhouette
    torso_left = np.array(
        [
            [cx, 18],
            [185, 22],
            [52, 54],  # outer deltoid/shoulder corner
            [68, 210],  # latissimus flare
            [96, 395],  # athletic waist taper
            [86, 595],  # hip flare
            [115, 695],
            [cx, 706],  # pointed belt tip
        ],
        dtype=np.float32,
    )
    torso_right = torso_left[1:-1][::-1].copy()
    torso_right[:, 0] = w - torso_right[:, 0]
    poly = np.round(np.vstack([torso_left, torso_right])).astype(np.int32)

    hard = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(hard, [poly], 255, cv2.LINE_AA)
    eroded = cv2.erode(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    alpha = np.clip(cv2.GaussianBlur(eroded.astype(np.float32) / 255.0, (0, 0), 7.5) * 0.95, 0.0, 0.95)

    # 3D sculpted chest & ab lighting
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - cx) / 245.0
    ny = (yy - 290.0) / 360.0
    base_shade = np.clip(0.32 + 0.68 * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(nx * nx + ny * ny * 0.45, 1.0))), 0.24, 1.05)
    # Subtle pectoral & abdominal muscle definition
    pec_highlight = 0.08 * np.exp(-(((np.abs(xx - cx) - 82.0) / 68.0) ** 2 + ((yy - 195.0) / 70.0) ** 2))
    ab_ripples = 0.04 * np.cos((yy - 320.0) * 0.075) * np.exp(-(((xx - cx) / 75.0) ** 2 + ((yy - 430.0) / 145.0) ** 2))
    shade = np.clip(base_shade + pec_highlight + ab_ripples, 0.22, 1.08)

    blue_canvas = _blue_fabric(shade, weave)
    red_canvas = _red_fabric(shade, weave)

    # Classic Spider-Man red chest + V-tapered center + pointed belt mask
    red_panel_left = np.array(
        [
            [cx, 14],
            [50, 48],
            [50, 145],  # broad red shoulder/pectoral yoke
            [176, 235],  # curves inward under pecs
            [208, 415],  # narrow red abdominal column
            [196, 566],  # waist above belt
            [82, 588],  # red belt flaring out to hips
            [108, 668],
            [cx, 706],  # V-belt center point
        ],
        dtype=np.float32,
    )
    red_panel_right = red_panel_left[1:-1][::-1].copy()
    red_panel_right[:, 0] = w - red_panel_right[:, 0]
    red_poly = np.round(np.vstack([red_panel_left, red_panel_right])).astype(np.int32)

    red_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(red_mask, [red_poly], 255, cv2.LINE_AA)

    # Radial + concentric scalloped spiderwebs across the red chest/abs/belt, centered at emblem
    hub = np.array([float(cx), 235.0], dtype=np.float32)
    webbed_red = red_canvas.copy()
    num_spokes = 18
    angles = np.linspace(0.0, 2.0 * np.pi, num_spokes, endpoint=False) - np.pi / 2.0
    for ang in angles:
        end = hub + np.array([np.cos(ang) * 520.0, np.sin(ang) * 540.0], dtype=np.float32)
        cv2.line(webbed_red, (int(hub[0]), int(hub[1])), (int(end[0]), int(end[1])), (18, 18, 24), 3, cv2.LINE_AA)

    for r in (62.0, 118.0, 178.0, 242.0, 312.0, 386.0, 462.0):
        for i in range(num_spokes):
            a1 = angles[i]
            a2 = angles[(i + 1) % num_spokes]
            if a2 < a1:
                a2 += 2.0 * np.pi
            amid = 0.5 * (a1 + a2)
            p0 = hub + np.array([np.cos(a1) * r, np.sin(a1) * r * 1.08], dtype=np.float32)
            p2 = hub + np.array([np.cos(a2) * r, np.sin(a2) * r * 1.08], dtype=np.float32)
            p1 = hub + np.array([np.cos(amid) * r * 0.91, np.sin(amid) * r * 0.91 * 1.08], dtype=np.float32)
            cv2.polylines(webbed_red, [_quad_bezier(p0, p1, p2, 14)], False, (18, 18, 24), 3, cv2.LINE_AA)

    canvas = np.where(red_mask[:, :, None] > 0, webbed_red, blue_canvas)
    # Crisp dark suit seam along red/blue boundary
    cv2.polylines(canvas, [red_poly], True, (18, 18, 26), 4, cv2.LINE_AA)

    # Central black Spider-Man chest emblem
    _draw_spider_emblem(canvas, cx=cx, cy=232, scale=1.08)

    canvas = np.where(hard[:, :, None] > 0, canvas, 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_pelvis_texture() -> np.ndarray:
    """Build 520x280 BGRA royal-blue pelvis/trunks piece bridging torso and thighs."""
    w, h = 520, 280
    weave = _spandex_weave(h, w)
    pts = np.array(
        [
            [45, 20],
            [475, 20],
            [455, 165],
            [325, 258],
            [260, 266],
            [195, 258],
            [65, 165],
        ],
        dtype=np.int32,
    )
    hard = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(hard, [pts], 255, cv2.LINE_AA)
    alpha = np.clip(cv2.GaussianBlur(hard.astype(np.float32) / 255.0, (0, 0), 8.0) * 0.94, 0.0, 0.94)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / 215.0
    shade = np.clip(0.32 + 0.65 * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(nx * nx, 1.0))), 0.25, 1.0)
    canvas = np.where(hard[:, :, None] > 0, _blue_fabric(shade, weave), 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_neck_texture() -> np.ndarray:
    """Build 260x220 BGRA red webbed neck/collar piece bridging shoulders and mask."""
    w, h = 260, 220
    weave = _spandex_weave(h, w)
    hard, alpha, shade = _capsule_alpha(h, w, top_r_frac=0.34, bot_r_frac=0.44, pad_y_frac=0.14, feather=7.0)
    canvas = _red_fabric(shade, weave)
    canvas = _draw_sleeve_webs(canvas, hard, num_cols=5, num_rings=4)
    canvas = np.where(hard[:, :, None] > 0, canvas, 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_upper_arm_texture() -> np.ndarray:
    """Build 240x460 BGRA upper-arm sleeve (outer red webbed strip on left + blue inner bicep)."""
    w, h = 240, 460
    weave = _spandex_weave(h, w)
    hard, alpha, shade = _capsule_alpha(h, w, top_r_frac=0.44, bot_r_frac=0.35, pad_y_frac=0.14)
    red_c = _red_fabric(shade, weave)
    blue_c = _blue_fabric(shade, weave)

    # Outer 60% width is classic Spider-Man webbed red strip; inner 40% is royal blue bicep panel
    red_region = np.zeros((h, w), dtype=np.uint8)
    red_region[:, : int(w * 0.60)] = 255
    red_region = cv2.bitwise_and(red_region, hard)

    webbed = _draw_sleeve_webs(red_c, red_region, num_cols=4, num_rings=7)
    canvas = np.where(red_region[:, :, None] > 0, webbed, blue_c)
    seam_x = int(w * 0.60)
    cv2.line(canvas, (seam_x, 0), (seam_x, h), (18, 18, 26), 3, cv2.LINE_AA)
    canvas = np.where(hard[:, :, None] > 0, canvas, 0)

    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_forearm_texture() -> np.ndarray:
    """Build 220x460 BGRA webbed red forearm & wrist gauntlet."""
    w, h = 220, 460
    weave = _spandex_weave(h, w)
    hard, alpha, shade = _capsule_alpha(h, w, top_r_frac=0.42, bot_r_frac=0.31, pad_y_frac=0.13)
    # Small blue upper-inner elbow wedge transitioning into full red webbed forearm glove
    red_c = _red_fabric(shade, weave)
    blue_c = _blue_fabric(shade, weave)

    blue_wedge = np.zeros((h, w), dtype=np.uint8)
    wedge_pts = np.array([[int(w * 0.60), 0], [w, 0], [w, int(h * 0.34)], [int(w * 0.72), int(h * 0.38)]], dtype=np.int32)
    cv2.fillPoly(blue_wedge, [wedge_pts], 255, cv2.LINE_AA)

    red_region = cv2.bitwise_and(hard, cv2.bitwise_not(blue_wedge))
    webbed = _draw_sleeve_webs(red_c, red_region, num_cols=5, num_rings=7)
    canvas = np.where(red_region[:, :, None] > 0, webbed, blue_c)
    cv2.polylines(canvas, [wedge_pts], False, (18, 18, 26), 3, cv2.LINE_AA)

    # Metallic silver web-shooter nozzle band at wrist!
    wrist_y = int(h * 0.84)
    cv2.rectangle(canvas, (int(w * 0.34), wrist_y - 8), (int(w * 0.66), wrist_y + 10), (190, 198, 205), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (int(w * 0.34), wrist_y - 8), (int(w * 0.66), wrist_y + 10), (35, 38, 44), 2, cv2.LINE_AA)

    canvas = np.where(hard[:, :, None] > 0, canvas, 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_thigh_texture() -> np.ndarray:
    """Build 260x480 BGRA royal-blue Spider-Man thigh segment."""
    w, h = 260, 480
    weave = _spandex_weave(h, w)
    hard, alpha, shade = _capsule_alpha(h, w, top_r_frac=0.45, bot_r_frac=0.35, pad_y_frac=0.14)
    canvas = np.where(hard[:, :, None] > 0, _blue_fabric(shade, weave), 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def _build_shin_boot_texture() -> np.ndarray:
    """Build 240x500 BGRA lower leg: royal-blue upper calf + V-cut red webbed Spider-Man boot."""
    w, h = 240, 500
    weave = _spandex_weave(h, w)
    hard, alpha, shade = _capsule_alpha(h, w, top_r_frac=0.42, bot_r_frac=0.32, pad_y_frac=0.13)
    red_c = _red_fabric(shade, weave)
    blue_c = _blue_fabric(shade, weave)

    boot_poly = np.array(
        [
            [0, int(h * 0.44)],
            [w // 2, int(h * 0.34)],  # Classic upward V-peak at front of shin!
            [w, int(h * 0.44)],
            [w, h],
            [0, h],
        ],
        dtype=np.int32,
    )
    boot_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(boot_mask, [boot_poly], 255, cv2.LINE_AA)
    boot_mask = cv2.bitwise_and(boot_mask, hard)

    webbed_boot = _draw_sleeve_webs(red_c, boot_mask, num_cols=5, num_rings=5)
    canvas = np.where(boot_mask[:, :, None] > 0, webbed_boot, blue_c)
    cv2.polylines(
        canvas,
        [np.array([[0, int(h * 0.44)], [w // 2, int(h * 0.34)], [w, int(h * 0.44)]], dtype=np.int32)],
        False,
        (18, 18, 26),
        4,
        cv2.LINE_AA,
    )
    canvas = np.where(hard[:, :, None] > 0, canvas, 0)
    bgra = np.dstack([canvas, np.round(alpha * 255.0).astype(np.uint8)])
    bgra[bgra[:, :, 3] == 0, :3] = 0
    return bgra


def build_spiderman_suit_assets() -> SpiderSuitAssets:
    """Pre-render all articulated Spider-Man suit BGRA textures."""
    return SpiderSuitAssets(
        torso=_build_torso_texture(),
        pelvis=_build_pelvis_texture(),
        neck=_build_neck_texture(),
        upper_arm=_build_upper_arm_texture(),
        forearm=_build_forearm_texture(),
        thigh=_build_thigh_texture(),
        shin_boot=_build_shin_boot_texture(),
    )


def extract_pose_array(
    pose_landmarks: Sequence[landmark_module.NormalizedLandmark],
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    """Convert 33 NormalizedLandmarks into a (33, 4) float32 array of [x_px, y_px, vis, pres]."""
    if len(pose_landmarks) < 29:
        return None
    arr = np.zeros((len(pose_landmarks), 4), dtype=np.float32)
    for i, lm in enumerate(pose_landmarks):
        vis = float(lm.visibility) if lm.visibility is not None else 1.0
        pres = float(lm.presence) if lm.presence is not None else 1.0
        arr[i] = (lm.x * frame_width, lm.y * frame_height, vis, pres)
    return arr


def fallback_face_anchors_from_pose(pose_arr: np.ndarray) -> np.ndarray | None:
    """Synthesize the 8 CANONICAL_FACE_ANCHORS from Pose head landmarks when FaceLandmarker misses."""
    if pose_arr[NOSE, 2] < 0.25 or pose_arr[LEFT_EYE, 2] < 0.25 or pose_arr[RIGHT_EYE, 2] < 0.25:
        return None

    # On a mirrored webcam frame facing the camera, RIGHT_EYE (5) is image-left, LEFT_EYE (2) is image-right
    eye_img_left = pose_arr[RIGHT_EYE, :2]
    eye_img_right = pose_arr[LEFT_EYE, :2]
    if eye_img_left[0] > eye_img_right[0]:
        eye_img_left, eye_img_right = eye_img_right, eye_img_left

    eye_mid = 0.5 * (eye_img_left + eye_img_right)
    eye_vec = eye_img_right - eye_img_left
    ipd = float(np.linalg.norm(eye_vec))
    if ipd < 8.0:
        return None

    right_unit = eye_vec / ipd
    down_unit = np.array([-right_unit[1], right_unit[0]], dtype=np.float32)

    forehead = eye_mid - down_unit * (0.99 * ipd)
    chin = eye_mid + down_unit * (1.78 * ipd)
    cheek_l = eye_mid - right_unit * (1.10 * ipd) + down_unit * (0.17 * ipd)
    cheek_r = eye_mid + right_unit * (1.10 * ipd) + down_unit * (0.17 * ipd)
    jaw_l = eye_mid - right_unit * (0.89 * ipd) + down_unit * (1.16 * ipd)
    jaw_r = eye_mid + right_unit * (0.89 * ipd) + down_unit * (1.16 * ipd)

    return np.stack(
        [eye_img_left, eye_img_right, forehead, chin, cheek_l, cheek_r, jaw_l, jaw_r],
        axis=0,
    )


def _warp_quad_onto_frame(
    frame: np.ndarray,
    tex_bgra: np.ndarray,
    src_quad: np.ndarray,
    dst_quad: np.ndarray,
    opacity: float,
) -> None:
    """Perspective-warp tex_bgra from src_quad -> dst_quad into a clipped ROI on frame."""
    if opacity <= 0.005:
        return

    frame_h, frame_w = frame.shape[:2]
    th, tw = tex_bgra.shape[:2]

    # Project full texture corners to determine screen ROI
    H_mat = cv2.getPerspectiveTransform(src_quad.astype(np.float32), dst_quad.astype(np.float32))
    corners = np.array(
        [[[0.0, 0.0], [float(tw), 0.0], [float(tw), float(th)], [0.0, float(th)]]],
        dtype=np.float32,
    )
    proj = cv2.perspectiveTransform(corners, H_mat)[0]

    x1 = max(0, int(np.floor(proj[:, 0].min())) - 2)
    y1 = max(0, int(np.floor(proj[:, 1].min())) - 2)
    x2 = min(frame_w, int(np.ceil(proj[:, 0].max())) + 2)
    y2 = min(frame_h, int(np.ceil(proj[:, 1].max())) + 2)

    if x2 <= x1 or y2 <= y1 or (x2 - x1) > frame_w * 2 or (y2 - y1) > frame_h * 2:
        return

    shift = np.array([[1.0, 0.0, -float(x1)], [0.0, 1.0, -float(y1)], [0.0, 0.0, 1.0]], dtype=np.float64)
    roi_H = shift @ H_mat

    warped = cv2.warpPerspective(
        tex_bgra,
        roi_H,
        (x2 - x1, y2 - y1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0) * float(np.clip(opacity, 0.0, 1.0))
    roi = frame[y1:y2, x1:x2]
    blended = warped[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[y1:y2, x1:x2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _overlay_limb(
    frame: np.ndarray,
    tex_bgra: np.ndarray,
    p_start: np.ndarray,
    p_end: np.ndarray,
    half_width: float,
    opacity: float,
    pad_y_frac: float = 0.14,
    flip_horiz: bool = False,
    end_extend: float = 0.0,
) -> None:
    """Align and warp a capsule limb texture between joint p_start and p_end."""
    vec = p_end - p_start
    length = float(np.linalg.norm(vec))
    if length < 6.0 or half_width < 3.0:
        return

    u = vec / length
    if end_extend != 0.0:
        p_end = p_end + u * (length * end_extend)
    # Scale normal so the capsule's visible radius (0.44 * tw -> half of 2*0.44) equals limb_radius
    n = np.array([-u[1], u[0]], dtype=np.float32) * (half_width / 0.88)

    th, tw = tex_bgra.shape[:2]
    y_top = th * pad_y_frac
    y_bot = th * (1.0 - pad_y_frac)

    if flip_horiz:
        src_quad = np.array([[tw, y_top], [0.0, y_top], [0.0, y_bot], [tw, y_bot]], dtype=np.float32)
    else:
        src_quad = np.array([[0.0, y_top], [tw, y_top], [tw, y_bot], [0.0, y_bot]], dtype=np.float32)

    dst_quad = np.array(
        [
            p_start + n,
            p_start - n,
            p_end - n,
            p_end + n,
        ],
        dtype=np.float32,
    )
    _warp_quad_onto_frame(frame, tex_bgra, src_quad, dst_quad, opacity)


def overlay_spiderman_suit(
    frame: np.ndarray,
    pose_arr: np.ndarray,
    assets: SpiderSuitAssets,
    opacity: float = 1.0,
) -> None:
    """Overlay the full articulated Spider-Man suit onto frame using MediaPipe Pose landmarks."""
    if opacity <= 0.005:
        return

    # Require visible shoulders to anchor body scale
    if pose_arr[LEFT_SHOULDER, 2] < 0.2 or pose_arr[RIGHT_SHOULDER, 2] < 0.2:
        return

    p_sh_a = pose_arr[RIGHT_SHOULDER, :2]  # typically image-left
    p_sh_b = pose_arr[LEFT_SHOULDER, :2]  # typically image-right
    p_hip_a = pose_arr[RIGHT_HIP, :2]
    p_hip_b = pose_arr[LEFT_HIP, :2]

    # Ensure consistent left-to-right ordering on image plane so quads never twist
    flipped_sides = False
    if p_sh_a[0] > p_sh_b[0]:
        p_sh_a, p_sh_b = p_sh_b, p_sh_a
        p_hip_a, p_hip_b = p_hip_b, p_hip_a
        flipped_sides = True

    sh_vec = p_sh_b - p_sh_a
    sh_span = float(np.linalg.norm(sh_vec))
    if sh_span < 18.0:
        return

    sh_unit = sh_vec / sh_span
    down_unit = np.array([-sh_unit[1], sh_unit[0]], dtype=np.float32)
    sh_mid = 0.5 * (p_sh_a + p_sh_b)

    # Synthesize fallback hips if hips have very low confidence
    if pose_arr[LEFT_HIP, 2] < 0.12 or pose_arr[RIGHT_HIP, 2] < 0.12:
        hip_mid_est = sh_mid + down_unit * (1.42 * sh_span)
        p_hip_a = hip_mid_est - sh_unit * (0.30 * sh_span)
        p_hip_b = hip_mid_est + sh_unit * (0.30 * sh_span)

    hip_mid = 0.5 * (p_hip_a + p_hip_b)

    # 1) Neck / collar piece bridging clavicle midpoint up toward head/chin
    neck_top = (
        0.5 * (pose_arr[MOUTH_LEFT, :2] + pose_arr[MOUTH_RIGHT, :2])
        if (pose_arr[MOUTH_LEFT, 2] > 0.25 and pose_arr[MOUTH_RIGHT, 2] > 0.25)
        else sh_mid - down_unit * (0.38 * sh_span)
    )
    _overlay_limb(
        frame,
        assets.neck,
        neck_top,
        sh_mid + down_unit * (0.12 * sh_span),
        half_width=0.25 * sh_span,
        opacity=opacity,
        pad_y_frac=0.14,
    )

    # 2) Pelvis / royal-blue trunks bridging waist and upper thighs
    pelvis_src = np.array([[45.0, 20.0], [475.0, 20.0], [455.0, 250.0], [65.0, 250.0]], dtype=np.float32)
    hip_out_a = p_hip_a - sh_unit * (0.20 * sh_span)
    hip_out_b = p_hip_b + sh_unit * (0.20 * sh_span)
    pelvis_dst = np.array(
        [
            hip_out_a - down_unit * (0.04 * sh_span),
            hip_out_b - down_unit * (0.04 * sh_span),
            hip_out_b + down_unit * (0.34 * sh_span),
            hip_out_a + down_unit * (0.34 * sh_span),
        ],
        dtype=np.float32,
    )
    _warp_quad_onto_frame(frame, assets.pelvis, pelvis_src, pelvis_dst, opacity)

    # 3) Legs: Thighs (hip -> knee) and Webbed Boots (knee -> ankle)
    leg_pairs = [
        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    ]
    for hip_idx, knee_idx, ankle_idx in leg_pairs:
        if pose_arr[hip_idx, 2] > 0.18 and pose_arr[knee_idx, 2] > 0.18:
            _overlay_limb(
                frame,
                assets.thigh,
                pose_arr[hip_idx, :2],
                pose_arr[knee_idx, :2],
                half_width=0.31 * sh_span,
                opacity=opacity,
                pad_y_frac=0.14,
            )
        if pose_arr[knee_idx, 2] > 0.18 and pose_arr[ankle_idx, 2] > 0.18:
            _overlay_limb(
                frame,
                assets.shin_boot,
                pose_arr[knee_idx, :2],
                pose_arr[ankle_idx, :2],
                half_width=0.24 * sh_span,
                opacity=opacity,
                pad_y_frac=0.13,
                end_extend=0.08,
            )

    # 4) Upper arms (drawn just behind shoulder yoke so deltoids & chest emblem blend cleanly)
    arm_specs = [
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, False ^ flipped_sides),
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, True ^ flipped_sides),
    ]
    for sh_i, el_i, _wr_i, flip_h in arm_specs:
        if pose_arr[sh_i, 2] > 0.2 and pose_arr[el_i, 2] > 0.2:
            _overlay_limb(
                frame,
                assets.upper_arm,
                pose_arr[sh_i, :2],
                pose_arr[el_i, :2],
                half_width=0.26 * sh_span,
                opacity=opacity,
                pad_y_frac=0.14,
                flip_horiz=flip_h,
            )

    # 5) Red-and-blue Spider-Man Torso with chest Spider Emblem & pointed V-belt
    torso_src = np.array(
        [
            [52.0, 22.0],
            [548.0, 22.0],
            [495.0, 706.0],
            [105.0, 706.0],
        ],
        dtype=np.float32,
    )
    sh_top_a = p_sh_a - sh_unit * (0.24 * sh_span) - down_unit * (0.14 * sh_span)
    sh_top_b = p_sh_b + sh_unit * (0.24 * sh_span) - down_unit * (0.14 * sh_span)
    torso_dst = np.array(
        [
            sh_top_a,
            sh_top_b,
            hip_out_b + down_unit * (0.20 * sh_span),
            hip_out_a + down_unit * (0.20 * sh_span),
        ],
        dtype=np.float32,
    )
    _warp_quad_onto_frame(frame, assets.torso, torso_src, torso_dst, opacity)

    # 6) Webbed Forearms & Gloves (drawn in front of torso so crossed/raised arms sit on top)
    for _sh_i, el_i, wr_i, flip_h in arm_specs:
        if pose_arr[el_i, 2] > 0.2 and pose_arr[wr_i, 2] > 0.2:
            _overlay_limb(
                frame,
                assets.forearm,
                pose_arr[el_i, :2],
                pose_arr[wr_i, :2],
                half_width=0.21 * sh_span,
                opacity=opacity,
                pad_y_frac=0.13,
                flip_horiz=flip_h,
                end_extend=0.08,
            )
