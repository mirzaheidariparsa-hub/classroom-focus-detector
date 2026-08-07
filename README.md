# 🎯 Classroom Focus Detector AI

<p align="center">

<img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&size=32&duration=2500&pause=800&color=00F7FF&center=true&vCenter=true&width=900&lines=Classroom+Focus+Detector+AI;Computer+Vision+%7C+Deep+Learning;YOLO+%2B+MediaPipe+%2B+Transformer;Privacy-Preserving+AI+System">

</p>

<p align="center">

<img src="https://img.shields.io/github/stars/mirzaheidariparsa-hub/inverse-challenge.9?style=for-the-badge&color=yellow">
<img src="https://img.shields.io/github/forks/mirzaheidariparsa-hub/inverse-challenge.9?style=for-the-badge">
<img src="https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch">

</p>


---

<p align="center">
<img src="https://media.giphy.com/media/v1.Y2lkPTc5MGI3NjExY2JjN2Q4OWQ2OGQ0ODk5Y2RjN2Y2Y2Q3YzQ5NzM5ZTkxZGMxM2U5NSZlcD12MV9naWZzX3NlYXJjaCZjdD1n/3oKIPEqDGUULpEU0aQ/giphy.gif" width="600">
</p>


# 🚀 Overview

**Classroom Focus Detector AI** is an advanced **Computer Vision + Deep Learning** system designed to analyze classroom activities anonymously and estimate student engagement levels in real time.

The system understands classroom behavior using AI models while preserving privacy by avoiding identity recognition.

> "Understand behavior, not identity."

---

# ✨ Core Features

| Feature | AI Capability |
|---|---|
| 🚀 Focus Detection | Student attention estimation |
| 👀 Head Direction | Looking direction analysis |
| 😴 Sleep Detection | Drowsiness recognition |
| 💬 Talking Detection | Activity classification |
| ✍️ Writing Detection | Learning activity tracking |
| 🙋 Hand Raising | Student interaction detection |
| 📱 Phone Detection | Distraction monitoring |
| 🎯 Tracking | Anonymous student tracking |
| 📊 Analytics | Engagement scoring |

---

# 🧠 AI Architecture
             🎥 Camera Input

                   │

                   ▼

          🎯 YOLO Detection Model

                   │

                   ▼

      🧍 MediaPipe Pose + FaceMesh

                   │

                   ▼

         🔄 ByteTrack Tracking

                   │

                   ▼

        🧠 Temporal Transformer

                   │

                   ▼

         📊 Engagement Prediction

                   │

                   ▼

          🎯 Focus Score Output

---

# ⚙️ Technology Stack

## 🧠 Artificial Intelligence

- PyTorch
- Transformer Networks
- Deep Learning
- Computer Vision


## 👁 Computer Vision

- OpenCV
- YOLO
- MediaPipe
- Object Tracking


## ⚡ Backend

- FastAPI
- REST API


## 📊 Visualization

- Matplotlib
- Plotly

---

# 🔒 Privacy First AI

Designed with responsible AI principles:

---

# 🏆 Competition Project

Developed for:

## 🥇 INNOVERSE USA AI Competition

### Challenge 9 — Classroom Focus Detector

---

# 📈 Roadmap

---

# 📸 Demo

Coming soon...


---

# 👨‍💻 Developer

## Parsa Mirzaheidari

**AI & Machine Learning Developer**

Specialized in:

- 🤖 Artificial Intelligence
- 👁 Computer Vision
- 🧠 Deep Learning
- 🐍 Python Development

---

# ⭐ Support

If you like this project:

⭐ Star the repository  
🍴 Fork the project  
🚀 Follow the development journey

---

<p align="center">

<b>Built with ❤️ and Artificial Intelligence</b>

</p>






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
