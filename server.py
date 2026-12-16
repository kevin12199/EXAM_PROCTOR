import base64
import csv
from datetime import datetime
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()
EVIDENCE_DIR = Path("evidence")
EVIDENCE_DIR.mkdir(exist_ok=True)
LOG_FILE = Path("proctor_log.csv")

# Initialize MediaPipe FaceLandmarker once at startup (IMAGE mode matches detect())
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=4,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

if not LOG_FILE.exists():
    with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["server_time", "session_id", "event", "reason", "faces_detected", "snapshot"]
        )


def decode_snapshot(data_url: str) -> np.ndarray:
    _, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_frame(frame: np.ndarray, session_id: str) -> str:
    filename = f"{session_id}_{datetime.now().strftime('%H%M%S_%f')}.jpg"
    out_path = EVIDENCE_DIR / filename
    cv2.imwrite(str(out_path), frame)
    return str(out_path)


def verify_frame_with_mediapipe(frame: np.ndarray) -> int:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect(mp_image)
    return len(result.face_landmarks) if result.face_landmarks else 0


@app.websocket("/ws/proctor")
async def proctor_socket(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            snap_path = ""
            faces_detected = -1

            if payload.get("snapshot_b64"):
                frame = decode_snapshot(payload["snapshot_b64"])
                if frame is not None:
                    snap_path = save_frame(frame, payload.get("session_id", "unknown"))
                    faces_detected = verify_frame_with_mediapipe(frame)

            with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        datetime.now().isoformat(),
                        payload.get("session_id", ""),
                        payload.get("event", ""),
                        payload.get("reason", ""),
                        faces_detected,
                        snap_path,
                    ]
                )

            await websocket.send_json(
                {
                    "status": "logged",
                    "faces_detected": faces_detected,
                    "snapshot": snap_path,
                }
            )
    except WebSocketDisconnect:
        pass