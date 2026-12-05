"""Spider-Mask computer vision pipeline using OpenCV and MediaPipe Tasks."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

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
                _ = (face_result, pose_result)

                draw_hand_skeletons(frame, hand_result)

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
