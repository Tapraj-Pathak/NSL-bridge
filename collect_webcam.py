"""
Guided webcam collector → appends sequences to an existing .npz → retrains LSTM.

Usage:
    python collect_webcam.py --labels BA BHA KA --reps 4
    python collect_webcam.py --all-from nsl_alphabets.json --reps 4
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from nsl_hands import HandTracker


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="*", default=[])
    p.add_argument("--all-from", default="", help="Load all labels from a JSON label map")
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--dataset", default="nsl_webcam.npz")
    p.add_argument("--model", default="models/nsl_lstm.pt")
    p.add_argument("--hand-model", default="models/hand_landmarker.task")
    p.add_argument("--no-train", action="store_true")
    return p.parse_args()


def hand_row(hand):
    row = []
    for lm in hand.landmarks:
        row.extend([lm.x, lm.y, lm.z])
    return row


def resample(buf, n):
    arr = np.array(buf, dtype=np.float32)
    idx = np.linspace(0, len(arr) - 1, n).astype(int)
    return arr[idx]


def overlay(frame, line1, line2=""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, line1, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if line2:
        cv2.putText(frame, line2, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def collect_reps(cap, tracker, label, reps, frames, hand_model):
    sequences = []
    rep = 0
    while rep < reps:
        # --- wait for SPACE to start ---
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if hands:
                tracker.draw(frame, hands)
            overlay(frame,
                    f"Sign: {label}  ({rep+1}/{reps})",
                    "SPACE = start recording   Q = quit")
            cv2.imshow("NSL Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                break
            if key == ord("q"):
                return sequences, True  # aborted

        # --- record until SPACE or buffer full ---
        buf = []
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if hands:
                tracker.draw(frame, hands)
            h0 = hand_row(hands[0]) if hands else [0.0] * 63
            h1 = hand_row(hands[1]) if len(hands) > 1 else [0.0] * 63
            buf.append(h0 + h1)
            cv2.circle(frame, (20, 20), 10, (0, 0, 255), -1)
            overlay(frame,
                    f"Recording {label}... {len(buf)} frames",
                    "SPACE = stop")
            cv2.imshow("NSL Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") or len(buf) >= frames * 3:
                break
            if key == ord("q"):
                return sequences, True

        if len(buf) < 5:
            overlay(frame, "Too short, try again")
            cv2.imshow("NSL Collector", frame)
            cv2.waitKey(800)
            continue

        sequences.append(resample(buf, frames))
        rep += 1

    return sequences, False


def load_existing(path):
    p = Path(path)
    if p.exists():
        d = np.load(p)
        return list(d["X"]), list(d["y"])
    return [], []


def main():
    args = parse_args()

    labels = list(args.labels)
    if args.all_from:
        lmap = json.loads(Path(args.all_from).read_text())
        labels = [lmap[k] for k in sorted(lmap, key=lambda x: int(x))]

    if not labels:
        print("No labels specified. Use --labels or --all-from.")
        sys.exit(1)

    # build / extend label map
    json_path = Path(args.dataset).with_suffix(".json")
    if json_path.exists():
        label_map = json.loads(json_path.read_text())
        # invert to name→idx
        name_to_idx = {v: int(k) for k, v in label_map.items()}
    else:
        label_map = {}
        name_to_idx = {}

    X_all, y_all = load_existing(args.dataset)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    with HandTracker(max_num_hands=2, min_detection_confidence=0.5,
                     model_path=args.hand_model) as tracker:
        for label in labels:
            # assign index
            if label not in name_to_idx:
                idx = len(name_to_idx)
                name_to_idx[label] = idx
                label_map[str(idx)] = label

            seqs, aborted = collect_reps(cap, tracker, label, args.reps, args.frames, args.hand_model)
            for s in seqs:
                X_all.append(s)
                y_all.append(name_to_idx[label])
            print(f"  {label}: +{len(seqs)} sequences")
            if aborted:
                print("Aborted.")
                break

    cap.release()
    cv2.destroyAllWindows()

    if not X_all:
        print("No data collected.")
        sys.exit(1)

    out = Path(args.dataset)
    np.savez(out, X=np.array(X_all, dtype=np.float32), y=np.array(y_all, dtype=np.int64))
    json_path.write_text(json.dumps(label_map, ensure_ascii=False, indent=2))
    print(f"\nSaved {len(X_all)} sequences → {out}")

    if not args.no_train:
        print("Training...")
        subprocess.run([sys.executable, "train_model.py",
                        "--dataset", str(out),
                        "--model", args.model,
                        "--epochs", "80"], check=True)


if __name__ == "__main__":
    main()
