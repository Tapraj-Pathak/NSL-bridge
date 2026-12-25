import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from nsl_hands import HandTracker

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None


class SignLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=0.3 if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/nsl_lstm.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--font", default="")
    parser.add_argument("--hand-model", default="models/hand_landmarker.task")
    parser.add_argument("--frames", type=int, default=60)
    return parser.parse_args()


def hand_row(hand):
    row = []
    for lm in hand.landmarks:
        row.extend([lm.x, lm.y, lm.z])
    return row


def put_label(frame, text, origin, font_path=""):
    if Image and font_path and Path(font_path).exists():
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ImageDraw.Draw(pil_img).text(origin, text, font=ImageFont.truetype(font_path, 36), fill=(0, 200, 0))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
    return frame


def predict(model, buffer, seq_len, device):
    arr = np.array(buffer, dtype=np.float32)
    # resize to seq_len frames
    if len(arr) != seq_len:
        indices = np.linspace(0, len(arr) - 1, seq_len).astype(int)
        arr = arr[indices]
    x = torch.tensor(arr).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits, dim=1)
    idx = logits.argmax(1).item()
    conf = probs[0, idx].item() * 100
    return idx, conf


SIDEBAR_W = 220


def make_sidebar(history, h):
    panel = np.zeros((h, SIDEBAR_W, 3), dtype=np.uint8)
    cv2.putText(panel, "Signs", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.line(panel, (0, 42), (SIDEBAR_W, 42), (80, 80, 80), 1)
    y = 82
    for label in reversed(history[-(h // 40):]):
        cv2.putText(panel, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 100), 2)
        y += 40
    cv2.putText(panel, "C=clear", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    return panel


def main():
    args = parse_args()

    ckpt = torch.load(args.model, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLSTM(ckpt["input_size"], ckpt["hidden_size"], ckpt["num_layers"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    label_map = ckpt.get("label_map") or {}

    recording = False
    buffer = []
    prediction = ""
    confidence = 0.0
    history = []
    status = "Press SPACE to start signing"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    with HandTracker(max_num_hands=2, min_detection_confidence=0.5, model_path=args.hand_model) as tracker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.detect(rgb)

            if hands:
                tracker.draw(frame, hands)

            if recording:
                h0 = hand_row(hands[0]) if hands else [0.0] * 63
                h1 = hand_row(hands[1]) if len(hands) > 1 else [0.0] * 63
                buffer.append(h0 + h1)
                cv2.circle(frame, (20, 20), 10, (0, 0, 255), -1)
                status = f"Recording... {len(buffer)} frames  (SPACE to stop)"

            cv2.putText(frame, status, (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if prediction:
                frame = put_label(frame, f"{prediction}  ({confidence:.0f}%)", (10, 50), args.font)

            sidebar = make_sidebar(history, frame.shape[0])
            cv2.imshow("NSL Translator  |  SPACE=record  Q=quit", np.hstack([frame, sidebar]))
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                if not recording:
                    buffer = []
                    prediction = ""
                    recording = True
                else:
                    recording = False
                    if len(buffer) < 5:
                        status = "Too short — try again"
                    else:
                        idx, confidence = predict(model, buffer, args.frames, device)
                        prediction = label_map.get(str(idx), str(idx))
                        history.append(prediction)
                        status = "Done — press SPACE to sign again"
            elif key == ord("c"):
                history.clear()
                prediction = ""
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
