import cv2
import mediapipe as mp
import numpy as np
import random
import math

# Shisha AR Filter - webcam overlay + mouth-open smoke particles
CAMERA_INDEX = 0
WINDOW_NAME = "Shisha AR Filter"
HOOKAH_FILE = "hookah.png"

# Tune these if the hookah appears too large/small or the mouthpiece misses the lips.
HOOKAH_SCALE = 1.0       # overall size multiplier
MOUTH_TIP_X = 0.985      # mouthpiece tip position inside hookah.png (0..1)
MOUTH_TIP_Y = 0.42       # mouthpiece tip position inside hookah.png (0..1)
MOUTH_OFFSET_X = 0       # pixels; positive moves hookah right
MOUTH_OFFSET_Y = 0       # pixels; positive moves hookah down
SMOKE_THRESHOLD = 0.035  # lower = easier to trigger smoke

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

hookah = cv2.imread(HOOKAH_FILE, cv2.IMREAD_UNCHANGED)
if hookah is None:
    raise FileNotFoundError(
        f"Couldn't find {HOOKAH_FILE}. Put hookah.png beside main.py"
    )
if hookah.shape[2] == 3:
    hookah = cv2.cvtColor(hookah, cv2.COLOR_BGR2BGRA)

particles = []


def alpha_overlay(background, foreground, x, y):
    """Draw BGRA foreground onto BGR background, clipping at frame edges."""
    height, width = background.shape[:2]
    h, w = foreground.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x1 >= x2 or y1 >= y2:
        return background

    fg = foreground[y1 - y:y2 - y, x1 - x:x2 - x]
    roi = background[y1:y2, x1:x2]
    alpha = fg[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (
        fg[:, :, :3].astype(np.float32) * alpha
        + roi.astype(np.float32) * (1 - alpha)
    ).astype(np.uint8)
    return background


def add_smoke(frame, origin=None):
    """Create and draw animated smoke particles."""
    if origin is not None:
        ox, oy = origin
        for _ in range(5):
            particles.append({
                "x": float(ox + random.randint(-8, 8)),
                "y": float(oy + random.randint(-5, 5)),
                "r": random.uniform(15, 25),
                "a": random.uniform(0.65, 0.90),
                "vx": random.uniform(-1.0, 1.0),
                "vy": random.uniform(-2.5, -1.0),
                "life": random.randint(35, 55),
            })

    smoke_color = np.zeros_like(frame, dtype=np.uint8)
    alpha_layer = np.zeros(frame.shape[:2], dtype=np.uint8)
    alive = []

    for particle in particles:
        particle["x"] += particle["vx"]
        particle["y"] += particle["vy"]
        particle["r"] *= 1.015
        particle["a"] *= 0.993
        particle["life"] -= 1

        if particle["life"] > 0 and particle["a"] > 0.025:
            center = (int(particle["x"]), int(particle["y"]))
            radius = max(3, int(particle["r"]))
            cv2.circle(
                smoke_color, center, radius,
                (155, 165, 180), -1, cv2.LINE_AA
            )
            cv2.circle(
                alpha_layer, center, radius,
                int(255 * particle["a"]), -1, cv2.LINE_AA
            )
            alive.append(particle)

    particles[:] = alive
    alpha_layer = cv2.GaussianBlur(alpha_layer, (0, 0), 12)
    alpha = (alpha_layer.astype(np.float32) / 255.0 * 0.95)[:, :, None]
    return np.clip(
        smoke_color.astype(np.float32) * alpha
        + frame.astype(np.float32) * (1.0 - alpha),
        0, 255
    ).astype(np.uint8)


def landmark_xy(landmarks, index, width, height):
    point = landmarks[index]
    return int(point.x * width), int(point.y * height)


cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    face_mesh.close()
    raise RuntimeError("Couldn't open webcam. Try changing CAMERA_INDEX to 1.")

print("Shisha AR Filter is running. Press ESC to quit.")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        smoke_now = False
        smoke_origin = None

        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0].landmark
            left_face = landmark_xy(landmarks, 234, width, height)
            right_face = landmark_xy(landmarks, 454, width, height)
            face_width = max(1, int(math.dist(left_face, right_face)))
            upper_lip = landmark_xy(landmarks, 13, width, height)
            lower_lip = landmark_xy(landmarks, 14, width, height)
            mouth_left = landmark_xy(landmarks, 61, width, height)
            mouth_right = landmark_xy(landmarks, 291, width, height)
            mouth_width = max(1, math.dist(mouth_left, mouth_right))
            mouth_open = math.dist(upper_lip, lower_lip) / mouth_width
            mouth_center = (
                (upper_lip[0] + lower_lip[0]) // 2,
                (upper_lip[1] + lower_lip[1]) // 2,
            )

            target_width = max(260, int(face_width * 1.75 * HOOKAH_SCALE))
            scale = target_width / hookah.shape[1]
            new_width = target_width
            new_height = max(1, int(hookah.shape[0] * scale))
            resized = cv2.resize(
                hookah, (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )
            tip_x = int(MOUTH_TIP_X * new_width)
            tip_y = int(MOUTH_TIP_Y * new_height)
            x = mouth_center[0] - tip_x + MOUTH_OFFSET_X
            y = mouth_center[1] - tip_y + MOUTH_OFFSET_Y
            alpha_overlay(frame, resized, x, y)

            if mouth_open > SMOKE_THRESHOLD:
                smoke_now = True
                smoke_origin = (mouth_center[0] + 8, mouth_center[1] - 3)

            cv2.putText(
                frame, f"Mouth: {'OPEN' if smoke_now else 'CLOSED'}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (70, 220, 90) if smoke_now else (230, 230, 230), 2
            )

        if smoke_now and smoke_origin is not None:
            frame = add_smoke(frame, smoke_origin)
        elif particles:
            frame = add_smoke(frame)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
