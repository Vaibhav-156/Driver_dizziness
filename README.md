# Driver Drowsiness Detection System

Real-time driver drowsiness detection using **MediaPipe FaceMesh** and the **Eye Aspect Ratio (EAR)** algorithm. When prolonged eye closure is detected, an audible alarm is triggered and a visual alert is displayed on-screen.

---

## Features

- Real-time webcam-based face & eye detection via MediaPipe FaceMesh
- Eye Aspect Ratio (EAR) computation using 6-point eye landmarks
- Configurable EAR threshold and consecutive-frame limit
- Non-blocking alarm playback (pygame) — no FPS drop
- Live HUD: EAR value, FPS counter, colour-coded eye contours (green = alert off, red = alert on)
- Modular, clean architecture ready for production / GitHub

---

## Project Structure

```
driver-drowsiness/
├── main.py              # Entry point — detection loop & HUD
├── config.py            # All tunable parameters (no magic numbers)
├── requirements.txt     # Python dependencies
├── assets/
│   └── alarm.wav        # Alarm sound file
└── utils/
    ├── __init__.py
    ├── ear.py           # EAR computation (vectorised NumPy)
    └── alarm.py         # Thread-safe, non-blocking alarm player
```

---

## Quick Start

### 1. Clone & enter the project

```bash
git clone <repo-url>
cd driver-drowsiness
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add an alarm sound

Place a short `.wav` file at `assets/alarm.wav`.  
You can generate one with the included helper:

```bash
python generate_alarm.py
```

### 5. Run

```bash
python main.py
```

Press **q** to quit.

---

## Configuration

All parameters live in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | 0.25 | EAR below this = eyes closed |
| `CONSEC_FRAMES_LIMIT` | 20 | Frames before alarm triggers |
| `CAMERA_INDEX` | 0 | Webcam device index |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | 640 × 480 | Processing resolution |
| `ALARM_SOUND_PATH` | `assets/alarm.wav` | Path to alarm WAV |
| `ALARM_VOLUME` | 0.8 | Playback volume (0.0–1.0) |

---

## How It Works

1. **Capture** — grab frame from webcam, resize.
2. **Detect** — MediaPipe FaceMesh extracts 468 facial landmarks.
3. **Compute EAR** — extract 6 points per eye, apply the EAR formula:

$$
\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \cdot \|P_1 - P_4\|}
$$

4. **State machine** — if average EAR stays below threshold for `N` consecutive frames → drowsy.
5. **Alert** — alarm plays in a background thread; stops when eyes reopen.

---

## Suggested Improvements

- **Yawn detection** — compute Mouth Aspect Ratio (MAR) using lip landmarks.
- **Head pose estimation** — detect nodding via 3D–2D landmark projection with `cv2.solvePnP`.
- **Logging / analytics** — write timestamped drowsiness events to a CSV or SQLite DB.
- **GPU acceleration** — use ONNX Runtime or TensorRT for FaceMesh inference.
- **Mobile deployment** — convert pipeline to MediaPipe Android/iOS SDK.
- **Multi-camera support** — IR camera for night-time operation.
- **Dashboard** — Flask / Streamlit web dashboard for fleet monitoring.
- **Model fine-tuning** — train a lightweight CNN on driver-specific eye data for better per-user accuracy.

---

## License

MIT
