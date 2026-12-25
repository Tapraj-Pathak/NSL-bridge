"""
Record your own reference sign sequences from webcam.

Usage:
    python record_references.py --signs aama aankha aaja
    python record_references.py --signs aama aankha --output my_sequences.npz

Controls:
    SPACE  - start / stop recording
    S      - skip current sign
    Q      - quit and save everything recorded so far
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from nsl_hands import HandTracker


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signs", nargs="+", required=True, help="List of sign names to record in order.")
    parser.add_argument("--output", default="nsl_sequences.npz")
    parser.add_argument("--hand-model", default="models/hand_landmarker.task")
    parser.add_argument("--camera", type=int, default=0)
    return parser.parse_args()


def hand_row(hand):
    row = []
    for lm in hand.landmarks:
        row.extend([lm.x, lm.y, lm.z])
    return row


def main():
    args = parse_args()

    # load existing sequences if file exists so we can append
    out_path = Path(args.output)
    label_path = out_path.with_suffix(".json")

    if out_path.exists():
        data = np.load(out_path)
        sequences = list(data["X"])
        labels = list(data["y"])
        with open(label_path) as f:
            index_to_label = json.load(f)
        label_to_index = {v: int(k) for k, v in index_to_label.items()}
        print(f"Loaded {len(sequences)} existing sequences.")
    else:
        sequences, labels = [], []
        index_to_label = {}
        label_to_index = {}

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    sign_list = args.signs
    sign_idx = 0

    recording = False
    buffer = []

    with HandTracker(max_num_hands=2, min_detection_confidence=0.5, model_path=args.hand_model) as tracker:
        while sign_idx < len(sign_list):
            current_sign = sign_list[sign_idx]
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
                status = f"Recording '{current_sign}'  {len(buffer)} frames  (SPACE to stop)"
            else:
                status = f"Ready for '{current_sign}'  ({sign_idx+1}/{len(sign_list)})  SPACE=record  S=skip  Q=save&quit"

            cv2.putText(frame, status, (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, f"Sign: {current_sign}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)

            cv2.imshow("Record References  |  SPACE=record  S=skip  Q=quit", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                if not recording:
                    buffer = []
                    recording = True
                else:
                    recording = False
                    if len(buffer) < 5:
                        print(f"  Too short, try again.")
                    else:
                        # pad/truncate to match existing sequence length if any
                        arr = np.array(buffer, dtype=np.float32)
                        print(f"  Saved '{current_sign}' — {len(arr)} frames")

                        # assign label index
                        if current_sign not in label_to_index:
                            new_idx = len(label_to_index)
                            label_to_index[current_sign] = new_idx
                            index_to_label[str(new_idx)] = current_sign

                        sequences.append(arr)
                        labels.append(label_to_index[current_sign])
                        sign_idx += 1

            elif key == ord("s"):
                print(f"  Skipped '{current_sign}'")
                recording = False
                sign_idx += 1

            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    if not sequences:
        print("Nothing recorded.")
        return

    # pad all sequences to the same length
    max_len = max(len(s) for s in sequences)
    feat_size = sequences[0].shape[1]
    X = np.zeros((len(sequences), max_len, feat_size), dtype=np.float32)
    for i, seq in enumerate(sequences):
        X[i, :len(seq)] = seq

    y = np.array(labels, dtype=np.int64)
    np.savez(out_path, X=X, y=y)
    with open(label_path, "w") as f:
        json.dump(index_to_label, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(sequences)} sequences -> {out_path}")
    print(f"Shape: {X.shape}  ({len(index_to_label)} classes)")
    print(f"Labels -> {label_path}")


if __name__ == "__main__":
    main()
