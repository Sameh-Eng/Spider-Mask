# Spider-Mask

Real-time augmented-reality mask and superhero suit overlay built with **Python**, **OpenCV**, and **MediaPipe Tasks** (`HandLandmarker`, `FaceLandmarker`, and `PoseLandmarker`).

Raise hand gestures in front of your webcam to equip Spider-Man, Venom, or Deadpool masks that automatically scale, center, and tilt with your head, or throw the Spider-Man web-shooter sign (`🤟`) to equip the full articulated Spider-Man suit and mask aligned to your body in real time.

---

## Gestures

| Gesture | Finger Pattern | HUD Label | Real-Time Overlay |
| :--- | :--- | :--- | :--- |
| **1 Finger** (`☝️`) | Index up; middle, ring, pinky down | `SPIDER-MAN MASK` | Red webbed Spider-Man mask with white-outlined glossy black eye lenses |
| **2 Fingers** (`✌️`) | Index + middle up; ring, pinky down | `VENOM MASK` | Glossy black symbiote Venom face with jagged white eyes, fangs, and tongue |
| **3 Fingers** | Index + middle + ring up; pinky down | `DEADPOOL MASK` | Tactical red-and-black Deadpool hood with expressive white eye patches |
| **Spider-Man Sign** (`🤟`) | Thumb + index + pinky up; middle, ring down | `SPIDER-MAN SUIT` | Full articulated red-and-blue Spider-Man suit (chest spider emblem, webbed sleeves, legs/boots) + Spider-Man mask |

---

## Controls

| Input | Action |
| :--- | :--- |
| `f` / `F` | Toggle fullscreen / windowed mode |
| `q` / `Q` / `Esc` | Quit application |
| Window border / `×` | Resize window freely or close cleanly |

---

## Setup & Usage

### 1. Prerequisites
- Python **3.10+**
- A connected webcam

### 2. Install Dependencies
```bash
pip install opencv-python mediapipe numpy
```

### 3. Run
```bash
python main.py
```
> **Note:** On the first run, `main.py` automatically downloads the official MediaPipe Tasks model bundles (`hand_landmarker.task`, `face_landmarker.task`, and `pose_landmarker_lite.task`) into the git-ignored `models/` directory.

---

## Project Structure

- `main.py` — Webcam capture loop, MediaPipe `VIDEO`-mode inference (`HandLandmarker`, `FaceLandmarker`, `PoseLandmarker`), 21-landmark gesture classification, temporal smoothing, and HUD rendering.
- `masks.py` — Procedural BGRA Spider-Man, Venom, and Deadpool masks, 8-point `FaceLandmarker` weighted affine head-pose solver, and feathered ROI alpha blending.
- `suit.py` — Pre-rendered BGRA Spider-Man suit components (torso with spider emblem, collar, pelvis/belt, webbed arms, thighs, and webbed boots) and real-time `PoseLandmarker` perspective limb/torso warping.
