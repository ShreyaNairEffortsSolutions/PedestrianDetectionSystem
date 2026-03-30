# Advanced ADAS — Pedestrian & Vehicle Safety System

**Authored by Shreya Nair**

> **Note:** The traffic simulation mode is a work-in-progress. Vehicle rendering uses OpenCV primitives (not 3D models), so cars appear as stylised shapes rather than photorealistic vehicles. Movement physics are approximated for gameplay feel rather than full physical accuracy — vehicles may behave somewhat unusually at extreme speeds or during rapid steering.

---

## What It Does

A real-time **Advanced Driver Assistance System (ADAS)** powered by a custom-trained YOLOv8 model. Three modes of operation:

| Mode | Description |
|------|-------------|
| **1 — Video Analysis** | Process any video file with full ADAS overlay (FCW, LDW, lane detection, distance & speed estimation) |
| **2 — Real-Time Webcam** | Live ADAS from your camera feed |
| **3 — Traffic Simulation** | Drive a virtual car on a perspective 3D road with AI traffic, weather, dashboard gauges, mini-map, and full ADAS warnings |

### ADAS Features
- **YOLOv8 object detection** with ByteTrack tracking
- **Forward Collision Warning (FCW)** with distance estimation
- **Lane Detection** (Canny + Hough transform) with temporal smoothing
- **Lane Departure Warning (LDW)**
- **Pedestrian danger prediction** using Kalman-filter trajectory forecasting
- **Monocular distance estimation** (bounding-box width method)
- **Relative speed estimation** per tracked object
- **Professional HUD** with top bar, bottom panel, and alert banners

### Simulation Features
- Perspective road with 1/distance foreshortening
- Day/night cycle with dynamic sky gradients and stars
- Weather system (clear, rain, fog, night) with visual effects
- AI traffic with braking, acceleration, and lane changes
- Animated pedestrians that cross the road
- Dashboard instrument cluster (speedometer, tachometer, fuel gauge)
- Rear-view mirror with trailing traffic
- Mini-map with vehicle positions
- Traffic signal system (red/yellow/green)
- Turn signals, brake lights, steering wheel
- Guardrails, roadside trees, hills

---

## Requirements

- **Python 3.10+**
- **OS:** Windows 10/11 or macOS (Apple Silicon M-series supported via MPS)
- **GPU (optional):** NVIDIA GPU with CUDA for faster inference; falls back to CPU if unavailable

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/adas-safety-system.git
cd adas-safety-system
```

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python majpjt.py
```

Select a mode from the interactive menu:
- Press **1** to process a video file
- Press **2** for live webcam ADAS
- Press **3** for the traffic simulation

You can also run a specific mode directly:
```bash
python majpjt.py --mode sim        # Launch simulation directly
python majpjt.py --mode webcam     # Launch webcam mode directly
python majpjt.py --mode video --video path/to/video.mp4
```

---

## Simulation Controls

| Key | Action |
|-----|--------|
| **W** / **↑** | Accelerate |
| **S** / **↓** | Brake |
| **A** / **←** | Steer left |
| **D** / **→** | Steer right |
| **Space** | Emergency brake |
| **C** | Cycle weather (clear → rain → fog → night) |
| **T** | Toggle fast time (day/night cycle speed) |
| **Q** / **Esc** | Quit |

---

## Project Structure

```
.
├── majpjt.py           # Main application (ADAS + simulation)
├── best.pt             # Trained YOLOv8 model weights
├── data.yaml           # Dataset configuration
├── train.py            # Model training script (reference)
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

---

## Model Training

The YOLOv8m model was trained on a pedestrian + vehicle dataset:

- **Classes:** pedestrian (0), vehicle (1)
- **Epochs:** 110
- **Results:** mAP50 = 0.770, mAP50-95 = 0.546, Precision = 0.809, Recall = 0.676

To retrain with your own data, edit `data.yaml` and run:
```bash
python train.py
```

---

## Command-Line Options

```
usage: majpjt.py [-h] [--mode {menu,video,webcam,sim}] [--model MODEL]
                 [--video VIDEO] [--output OUTPUT] [--conf CONF]
                 [--fcw-danger FCW_DANGER] [--fcw-warning FCW_WARNING]

optional arguments:
  --mode        Run mode: menu (default), video, webcam, or sim
  --model       Path to YOLO .pt model (default: best.pt)
  --video       Input video path (for video mode)
  --output      Output video path (default: output_adas.mp4)
  --conf        Detection confidence threshold (default: 0.35)
  --fcw-danger  FCW danger distance in metres (default: 8.0)
  --fcw-warning FCW warning distance in metres (default: 20.0)
```

---

## Platform Notes

### Windows
- CUDA GPU recommended for real-time video/webcam modes
- Arrow keys and WASD both work in simulation
- Tested on Python 3.10–3.14

### macOS (Apple Silicon)
- Runs on MPS (Metal Performance Shaders) backend automatically
- No CUDA needed — M1/M2/M3/M4 chips are supported natively by PyTorch/Ultralytics
- Install Python via [python.org](https://www.python.org/downloads/) or Homebrew

### CPU-only
- Works on any machine, just slower for video/webcam YOLO inference
- Simulation mode runs at full speed regardless (no model inference needed for rendering)

---

## License

This project is for educational and research purposes.
