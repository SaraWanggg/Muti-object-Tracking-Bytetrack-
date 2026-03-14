# Multi-Object Tracking with Kalman Filter and ByteTrack

This project implements multi-object tracking using Kalman Filters, HOG pedestrian detection, and ByteTrack-inspired association.

## Project Structure

```
tracking_project/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── kalman_filter.py      # Kalman Filter implementation
│   ├── track.py              # Track class (wraps KF + metadata)
│   ├── tracker.py            # ByteTracker and SimpleTracker
│   └── utils.py              # IoU, matching utilities         
├── data/
│   └── MOT17/                # Input videos here
├── output/                   # Tracked videos
├── main.py                   # Main tracking script
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic tracking on video:
```bash
python main.py --input data/videos/vid.mp4 --output output/tracked.mp4
```

### With real-time display:
```bash
python main.py --input data/videos/vid.mp4 --output output/tracked.mp4 --display
```

### Using in your own code:

```python
from src.tracker import SimpleTracker

# Initialize tracker
tracker = SimpleTracker(
    match_thresh=0.3,    # IoU threshold for matching
    max_age=30,          # Max frames to keep lost tracks
    n_init=3             # Frames needed to confirm track
)

# For each frame:
detections = [[x, y, w, h], ...]  # Your detections
active_tracks = tracker.update(detections)

# Access track info
for track in active_tracks:
    track_id = track.track_id
    bbox = track.get_current_box() 
    print(f"Track {track_id}: {bbox}")
```

## Components

### 1. **Kalman Filter** (`kalman_filter.py`)
- 8-state constant velocity model: [x, y, w, h, vx, vy, vw, vh]
- Predicts object position and size
- Updates with measurements

### 2. **Track** (`track.py`)
- Wraps Kalman Filter with lifecycle management
- States: tentative → confirmed → lost
- Maintains track history and metadata

### 3. **Tracker** (`tracker.py`)
- **SimpleTracker**: Single-stage matching (for HOG without scores)
- **ByteTracker**: Two-stage matching with high/low confidence splits

### 4. **Utilities** (`utils.py`)
- IoU calculation
- Hungarian algorithm matching
- Coordinate conversions

# Muti-object-Tracking-Bytetrack-
