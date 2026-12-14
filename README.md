# Shisha AR Filter

A real-time webcam AR filter built with **Python, OpenCV, and MediaPipe Face Mesh**. It overlays a transparent hookah image, aligns the mouthpiece with the user's lips, and renders animated smoke particles when the mouth opens.

## Features

- Real-time face landmark tracking with MediaPipe Face Mesh.
- Transparent hookah overlay positioned relative to the face and mouth.
- Mouth-open detection using lip landmark distances.
- Animated smoke particles triggered by mouth opening.
- Adjustable overlay scale, mouthpiece alignment, and smoke sensitivity.
- Webcam preview with an `ESC` key exit.

## Project Structure

```text
Shisha-AR-Filter/
├── main.py       # Main application
├── hookah.png    # Transparent hookah overlay asset
├── README.md     # Project documentation
└── .gitignore
```

## Requirements

- Python 3.9+
- A webcam
- Windows is supported (the camera capture currently uses `cv2.CAP_DSHOW`).

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/HBE-2206/Shisha-AR-Filter.git
   cd Shisha-AR-Filter
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv venv
   ```

   Windows CMD:

   ```bat
   venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install opencv-python mediapipe numpy
   ```

4. Run the filter:

   ```bash
   python main.py
   ```

Press **ESC** to close the camera window.

## Configuration

The following constants near the top of `main.py` can be adjusted:

| Setting | Purpose |
|---|---|
| `CAMERA_INDEX` | Webcam device index (`0` by default) |
| `HOOKAH_SCALE` | Overall overlay size multiplier |
| `MOUTH_TIP_X`, `MOUTH_TIP_Y` | Mouthpiece tip location inside `hookah.png` (normalized 0–1 coordinates) |
| `MOUTH_OFFSET_X`, `MOUTH_OFFSET_Y` | Fine horizontal/vertical position adjustments in pixels |
| `SMOKE_THRESHOLD` | Mouth-opening threshold used to trigger smoke |

## How It Works

1. OpenCV captures frames from the webcam and mirrors the image.
2. MediaPipe Face Mesh detects facial landmarks.
3. The distance between the upper and lower lip landmarks is normalized by mouth width to estimate mouth opening.
4. The transparent hookah image is resized according to face width and positioned so its mouthpiece aligns with the lips.
5. When the mouth-opening ratio exceeds `SMOKE_THRESHOLD`, animated smoke particles are emitted near the mouth.

## Notes

- Keep `main.py` and `hookah.png` in the same directory.
- If the webcam does not open, try changing `CAMERA_INDEX` to `1` (or another available camera index).
- The `.gitignore` excludes the virtual environment and Python cache files.

## Tech Stack

Python · OpenCV · MediaPipe · NumPy

---

Created as an experimental computer-vision and augmented-reality project.
