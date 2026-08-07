# Classroom Focus Detector

A privacy-first ML system that estimates **classroom-level engagement** from a camera stream — without identifying individual students.

> **Anonymity by construction.** No face recognition. No identity storage. Frames are processed in-memory and zeroed after feature extraction. Only aggregate metrics are persisted.

---

## Project layout

```
inverse-challenge9-base/
├── run.py                     # CLI entry point
├── app/main.py                # CLI commands
├── core/
│   ├── config.py              # all settings
│   ├── bootstrap.py           # logging + directory setup
│   └── utils.py
├── pipeline/focus_pipeline.py # main orchestrator
├── modules/
│   ├── ingestion/             # camera/video + frame sampling
│   ├── detection/             # MediaPipe face/pose landmarks
│   ├── tracking/              # session-only centroid tracker
│   ├── features/              # gaze, head pose, posture, motion
│   ├── prediction/            # engagement classifier
│   ├── aggregation/           # classroom-level %
│   ├── analysis/              # trend + change-point detection
│   ├── privacy/               # frame zeroing + audit log
│   └── export/                # JSON/CSV/HTML reports + charts
├── training/                  # DAiSEE prepare / extract / train
├── api/                       # FastAPI server + routes
├── ui/dashboard.html          # web dashboard
└── tests/
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# Smoke test (no camera)
python run.py demo

# Live webcam / RTSP
python run.py stream 0

# Offline video + report
python run.py offline video.avi --report data/output/report.json

# API + dashboard
python run.py serve

# Verify DAiSEE dataset
python run.py verify-dataset data/input/DAiSEE

# Train (when ready)
python run.py train data/input/DAiSEE --max-clips 500   # quick
python run.py train data/input/DAiSEE                  # full dataset
```

---

## Training later

Place DAiSEE under `data/input/DAiSEE/` (already gitignored). Feature cache goes to `data/cache/daisee_features/` so interrupted runs resume automatically.

```bash
python run.py train data/input/DAiSEE \
  --max-frames 30 \
  --fps 1.0 \
  --out models/weights/engagement_gb.joblib
```

Without a trained model the system uses a transparent heuristic fallback.

---

## Configuration

All tunables in `core/config.py`.
