from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp


HAND_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


class Hand:
    def __init__(self, landmarks, raw=None):
        self.landmarks = landmarks
        self.raw = raw


def ensure_hand_model(model_path="models/hand_landmarker.task"):
    path = Path(model_path)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand model to {path}...")
    print("This only happens once.")
    try:
        urlretrieve(HAND_LANDMARKER_URL, path)
    except Exception as exc:
        raise RuntimeError(
            "Could not download MediaPipe's hand_landmarker.task model. "
            "Check your internet connection, or manually download it from:\n"
            f"{HAND_LANDMARKER_URL}\n"
            f"Then save it as: {path}"
        ) from exc
    return path


class HandTracker:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.7, model_path="models/hand_landmarker.task"):
        self.legacy = hasattr(mp, "solutions")
        self.drawer = None
        self.mp_hands = None
        self.hands = None
        self.detector = None

        if self.legacy:
            self.mp_hands = mp.solutions.hands
            self.drawer = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
            )
        else:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            model_file = ensure_hand_model(model_path)
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_file)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame):
        if self.legacy:
            results = self.hands.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return []
            return [Hand(list(raw.landmark), raw=raw) for raw in results.multi_hand_landmarks]

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.detector.detect(image)
        if not result.hand_landmarks:
            return []
        return [Hand(lms) for lms in result.hand_landmarks]

    def draw(self, frame, hands):
        for hand in hands:
            if self.legacy and hand.raw is not None:
                self.drawer.draw_landmarks(frame, hand.raw, self.mp_hands.HAND_CONNECTIONS)
                continue
            height, width, _ = frame.shape
            points = [(int(lm.x * width), int(lm.y * height)) for lm in hand.landmarks]
            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
            for point in points:
                cv2.circle(frame, point, 4, (0, 0, 255), -1)

    def close(self):
        if self.hands is not None:
            self.hands.close()
        if self.detector is not None:
            self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
