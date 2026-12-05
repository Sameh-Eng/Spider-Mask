"""Spider-Mask computer vision pipeline using OpenCV and MediaPipe Tasks."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from pathlib import Path
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import landmark as landmark_module
import numpy as np

import masks
import suit

WINDOW_NAME = "Spider-Mask"
MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_URLS: dict[str, str] = {
    "hand": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
    "pose": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}

MODEL_FILENAMES: dict[str, str] = {
    "hand": "hand_landmarker.task",
    "face": "face_landmarker.task",
    "pose": "pose_landmarker_lite.task",
}

GESTURE_SPIDERMAN_MASK = "SPIDER-MAN MASK"
GESTURE_VENOM_MASK = "VENOM MASK"
GESTURE_DEADPOOL_MASK = "DEADPOOL MASK"
GESTURE_SPIDERMAN_SUIT = "SPIDER-MAN SUIT"

GESTURE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    GESTURE_SPIDERMAN_MASK: (60, 50, 235),
    GESTURE_VENOM_MASK: (245, 245, 245),
    GESTURE_DEADPOOL_MASK: (45, 35, 200),
    GESTURE_SPIDERMAN_SUIT: (0, 200, 255),
}

FINGER_LANDMARKS: dict[str, tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def ensure_models(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Ensure required MediaPipe .task model bundles exist locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for key, filename in MODEL_FILENAMES.items():
        target = models_dir / filename
        if not target.is_file() or target.stat().st_size == 0:
            url = MODEL_URLS[key]
            tmp_path = target.with_suffix(".task.part")
            print(f"Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, tmp_path)
                tmp_path.replace(target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        paths[key] = target

    return paths


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the interior angle in degrees at vertex b formed by segments ba and bc."""
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 0.0
    cos_angle = float(np.dot(ba, bc)) / denom
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def _is_finger_extended(
    pts: np.ndarray,
    mcp: int,
    pip: int,
    dip: int,
    tip: int,
) -> bool:
    """Check whether a non-thumb finger is extended using scale/rotation-invariant geometry."""
    wrist = pts[0]
    wrist_to_tip = float(np.linalg.norm(pts[tip] - wrist))
    wrist_to_pip = float(np.linalg.norm(pts[pip] - wrist))
    wrist_to_dip = float(np.linalg.norm(pts[dip] - wrist))

    pip_angle = _joint_angle_deg(pts[mcp], pts[pip], pts[tip])
    mcp_angle = _joint_angle_deg(wrist, pts[mcp], pts[tip])

    return (
        wrist_to_tip > wrist_to_pip * 1.06
        and wrist_to_tip > wrist_to_dip
        and pip_angle > 130.0
        and mcp_angle > 125.0
    )


def _is_thumb_extended(pts: np.ndarray) -> bool:
    """Check whether the thumb is extended outward away from the palm."""
    palm_size = float(np.linalg.norm(pts[9] - pts[0]))
    if palm_size < 1e-6:
        return False

    cmc_mcp_angle = _joint_angle_deg(pts[1], pts[2], pts[4])
    mcp_ip_angle = _joint_angle_deg(pts[2], pts[3], pts[4])

    tip_to_pinky_mcp = float(np.linalg.norm(pts[4] - pts[17]))
    ip_to_pinky_mcp = float(np.linalg.norm(pts[3] - pts[17]))
    tip_to_index_mcp = float(np.linalg.norm(pts[4] - pts[5]))
    tip_to_middle_mcp = float(np.linalg.norm(pts[4] - pts[9]))

    return (
        cmc_mcp_angle > 130.0
        and mcp_ip_angle > 125.0
        and tip_to_pinky_mcp > ip_to_pinky_mcp
        and tip_to_index_mcp > 0.35 * palm_size
        and tip_to_middle_mcp > 0.50 * palm_size
    )


def classify_hand_gesture(
    hand_landmarks: Sequence[landmark_module.NormalizedLandmark],
    frame_width: int,
    frame_height: int,
) -> str | None:
    """Classify 21 hand landmarks into one of the four target Spider-Mask gestures."""
    if len(hand_landmarks) < 21:
        return None

    pts = np.array(
        [(lm.x * frame_width, lm.y * frame_height) for lm in hand_landmarks[:21]],
        dtype=np.float32,
    )

    thumb_up = _is_thumb_extended(pts)
    fingers_up = {
        name: _is_finger_extended(pts, *indices)
        for name, indices in FINGER_LANDMARKS.items()
    }

    index_up = fingers_up["index"]
    middle_up = fingers_up["middle"]
    ring_up = fingers_up["ring"]
    pinky_up = fingers_up["pinky"]

    # Spider-Man hand sign: thumb + index + pinky up, middle + ring down
    if thumb_up and index_up and not middle_up and not ring_up and pinky_up:
        return GESTURE_SPIDERMAN_SUIT

    # 1 raised finger: index up, middle/ring/pinky down
    if index_up and not middle_up and not ring_up and not pinky_up:
        return GESTURE_SPIDERMAN_MASK

    # 2 raised fingers: index + middle up, ring/pinky down
    if index_up and middle_up and not ring_up and not pinky_up:
        return GESTURE_VENOM_MASK

    # 3 raised fingers: index + middle + ring up, pinky down
    if index_up and middle_up and ring_up and not pinky_up:
        return GESTURE_DEADPOOL_MASK

    return None


def detect_active_gesture(
    hand_result: vision.HandLandmarkerResult,
    frame_width: int,
    frame_height: int,
) -> str | None:
    """Return the first recognized gesture across detected hands in the current frame."""
    for hand_landmarks in hand_result.hand_landmarks:
        gesture = classify_hand_gesture(hand_landmarks, frame_width, frame_height)
        if gesture is not None:
            return gesture
    return None


def draw_gesture_overlay(frame: np.ndarray, gesture_name: str | None) -> None:
    """Render the active gesture banner on the webcam frame."""
    if not gesture_name:
        return

    accent = GESTURE_COLORS_BGR.get(gesture_name, (0, 220, 255))
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.85
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(
        gesture_name, font, font_scale, thickness
    )

    pad_x, pad_y = 18, 14
    x1, y1 = 20, 20
    x2 = min(frame.shape[1] - 20, x1 + text_w + pad_x * 2)
    y2 = min(frame.shape[0] - 20, y1 + text_h + baseline + pad_y * 2)

    roi = frame[y1:y2, x1:x2]
    if roi.size > 0:
        backdrop = np.full_like(roi, (20, 20, 20))
        cv2.addWeighted(backdrop, 0.72, roi, 0.28, 0.0, dst=roi)

    cv2.rectangle(frame, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
    text_org = (x1 + pad_x, y1 + pad_y + text_h)
    cv2.putText(
        frame,
        gesture_name,
        text_org,
        font,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        gesture_name,
        text_org,
        font,
        font_scale,
        accent,
        thickness,
        cv2.LINE_AA,
    )


def draw_hand_skeletons(
    frame: np.ndarray,
    hand_result: vision.HandLandmarkerResult,
) -> None:
    """Draw 21-landmark hand skeletons onto the BGR frame in place."""
    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand_landmarks in hand_result.hand_landmarks:
        vision.drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=hand_landmarks,
            connections=connections,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style,
        )


def open_webcam(camera_index: int = 0) -> cv2.VideoCapture:
    """Open the default webcam, falling back to DirectShow on Windows if needed."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and sys.platform == "win32":
        cap.release()
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    return cap


def main() -> int:
    model_paths = ensure_models()
    mask_assets: dict[str, np.ndarray] = {
        GESTURE_SPIDERMAN_MASK: masks.build_spiderman_mask(),
        GESTURE_VENOM_MASK: masks.build_venom_mask(),
        GESTURE_DEADPOOL_MASK: masks.build_deadpool_mask(),
    }
    suit_assets = suit.build_spiderman_suit_assets()

    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_buffer=model_paths["hand"].read_bytes()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_buffer=model_paths["face"].read_bytes()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_buffer=model_paths["pose"].read_bytes()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = open_webcam(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    is_fullscreen = False
    start_ms = int(time.monotonic() * 1000)
    last_timestamp_ms = -1
    gesture_history: deque[str | None] = deque(maxlen=3)
    mask_opacities: dict[str, float] = {name: 0.0 for name in mask_assets}
    suit_opacity = 0.0
    smoothed_face_affine: np.ndarray | None = None
    smoothed_pose: np.ndarray | None = None

    try:
        with (
            vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker,
            vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
            vision.PoseLandmarker.create_from_options(pose_options) as pose_landmarker,
        ):
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("Warning: Failed to read frame from webcam.", file=sys.stderr)
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int(time.monotonic() * 1000) - start_ms,
                )
                last_timestamp_ms = timestamp_ms

                hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
                pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)

                frame_h, frame_w = frame.shape[:2]
                raw_gesture = detect_active_gesture(hand_result, frame_w, frame_h)
                gesture_history.append(raw_gesture)
                top_gesture, count = Counter(gesture_history).most_common(1)[0]
                active_gesture = top_gesture if count >= 2 else raw_gesture

                for mask_name in mask_opacities:
                    is_target = active_gesture == mask_name or (
                        mask_name == GESTURE_SPIDERMAN_MASK
                        and active_gesture == GESTURE_SPIDERMAN_SUIT
                    )
                    target_alpha = 1.0 if is_target else 0.0
                    new_alpha = mask_opacities[mask_name] + (
                        target_alpha - mask_opacities[mask_name]
                    ) * 0.35
                    mask_opacities[mask_name] = 0.0 if new_alpha < 0.01 else new_alpha

                target_suit_alpha = (
                    1.0 if active_gesture == GESTURE_SPIDERMAN_SUIT else 0.0
                )
                suit_opacity += (target_suit_alpha - suit_opacity) * 0.35
                if suit_opacity < 0.01:
                    suit_opacity = 0.0

                if pose_result.pose_landmarks:
                    raw_pose = suit.extract_pose_array(
                        pose_result.pose_landmarks[0], frame_w, frame_h
                    )
                    if raw_pose is not None:
                        if smoothed_pose is None:
                            smoothed_pose = raw_pose
                        else:
                            smoothed_pose[:, :2] = (
                                0.72 * raw_pose[:, :2] + 0.28 * smoothed_pose[:, :2]
                            )
                            smoothed_pose[:, 2:] = raw_pose[:, 2:]
                else:
                    smoothed_pose = None

                face_anchors: np.ndarray | None = None
                if face_result.face_landmarks:
                    face_anchors = masks.extract_face_anchors(
                        face_result.face_landmarks[0], frame_w, frame_h
                    )
                elif smoothed_pose is not None:
                    face_anchors = suit.fallback_face_anchors_from_pose(smoothed_pose)

                if face_anchors is not None:
                    raw_affine = masks.compute_face_affine(face_anchors)
                    if smoothed_face_affine is None:
                        smoothed_face_affine = raw_affine
                    else:
                        smoothed_face_affine = (
                            0.72 * raw_affine + 0.28 * smoothed_face_affine
                        )
                else:
                    smoothed_face_affine = None

                if smoothed_pose is not None and suit_opacity > 0.0:
                    suit.overlay_spiderman_suit(
                        frame, smoothed_pose, suit_assets, opacity=suit_opacity
                    )

                if smoothed_face_affine is not None:
                    for mask_name, mask_bgra in mask_assets.items():
                        opacity = mask_opacities[mask_name]
                        if opacity > 0.0:
                            masks.overlay_warped_mask(
                                frame, mask_bgra, smoothed_face_affine, opacity=opacity
                            )

                draw_hand_skeletons(frame, hand_result)
                draw_gesture_overlay(frame, active_gesture)

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("f"), ord("F")):
                    is_fullscreen = not is_fullscreen
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                    )
                    continue

                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
