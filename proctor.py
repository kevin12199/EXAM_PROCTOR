import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=2,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -330.0, -65.0),    # Chin (152)
        (-225.0, 170.0, -135.0),  # Eye corner (33)
        (225.0, 170.0, -135.0),   # Eye corner (263)
        (-150.0, -150.0, -125.0), # Mouth corner (61)
        (150.0, -150.0, -125.0),  # Mouth corner (291)
    ],
    dtype=np.float64,
)
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

YAW_THRESHOLD = 20.0
PITCH_THRESHOLD = 18.0
GAZE_LOW = 0.35
GAZE_HIGH = 0.65
GRACE_PERIOD = 1.5

def gaze_ratio(landmarks, outer_idx, inner_idx, iris_indices):
    iris_x = np.mean([landmarks[i].x for i in iris_indices])
    min_x = min(landmarks[outer_idx].x, landmarks[inner_idx].x)
    max_x = max(landmarks[outer_idx].x, landmarks[inner_idx].x)
    return float(np.clip((iris_x - min_x) / max(max_x - min_x, 1e-6), 0.0, 1.0))

look_away_start = None
cap = cv2.VideoCapture(0)
start_ms = int(time.time() * 1000)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int(time.time() * 1000) - start_ms

    results = landmarker.detect_for_video(mp_image, timestamp_ms)
    status_text = "FOCUSED"
    status_color = (0, 255, 0)
    violation_reason = None

    if not results.face_landmarks:
        violation_reason = "NO FACE DETECTED"
    elif len(results.face_landmarks) > 1:
        violation_reason = "MULTIPLE FACES DETECTED"
    else:
        landmarks = results.face_landmarks[0]
        image_points = np.array(
            [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in LANDMARK_IDS],
            dtype=np.float64,
        )
        camera_matrix = np.array(
            [[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]],
            dtype=np.float64,
        )
        _, rot_vec, _ = cv2.solvePnP(
            MODEL_POINTS, image_points, camera_matrix, np.zeros((4, 1))
        )
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        pitch = angles[0] * 360
        yaw = angles[1] * 360
        g1 = gaze_ratio(landmarks, 33, 133, [468, 469, 470, 471, 472])
        g2 = gaze_ratio(landmarks, 263, 362, [473, 474, 475, 476, 477])
        gaze = (g1 + g2) / 2.0

        if abs(yaw) > YAW_THRESHOLD:
            violation_reason = f"HEAD {'LEFT' if yaw < 0 else 'RIGHT'} ({int(abs(yaw))} deg)"
        elif abs(pitch) > PITCH_THRESHOLD:
            violation_reason = "HEAD UP/DOWN"
        elif gaze < GAZE_LOW or gaze > GAZE_HIGH:
            violation_reason = f"EYES {'LEFT' if gaze < GAZE_LOW else 'RIGHT'} ({gaze:.2f})"

    if violation_reason:
        if look_away_start is None:
            look_away_start = time.time()
        elapsed = time.time() - look_away_start
        if elapsed >= GRACE_PERIOD:
            status_text = f"CHEATING ALERT: {violation_reason}"
            status_color = (0, 0, 255)
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12)
        else:
            status_text = f"WARNING ({GRACE_PERIOD - elapsed:.1f}s): {violation_reason}"
            status_color = (0, 165, 255)
    else:
        look_away_start = None

    cv2.putText(frame, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)
    cv2.imshow("Exam Proctor", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()