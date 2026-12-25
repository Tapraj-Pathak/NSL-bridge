import argparse
import time
from pathlib import Path

import cv2
import pandas as pd

from nsl_hands import HandTracker


DEFAULT_LABELS = ["Namaste", "Ka", "Kha", "Ga"]


def parse_args():
    parser = argparse.ArgumentParser(description="Collect hand landmark samples for Nepali Sign Language signs.")
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS, help="Sign labels to collect, separated by spaces.")
    parser.add_argument("--samples", type=int, default=100, help="Number of detected frames to save per label.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--output", default="nsl_dataset.csv", help="CSV file to write.")
    parser.add_argument("--ready-seconds", type=float, default=3.0, help="Pause before each label starts.")
    parser.add_argument("--hand-model", default="models/hand_landmarker.task", help="MediaPipe task model path for newer MediaPipe versions.")
    return parser.parse_args()


def landmarks_to_row(hand):
    row = []
    for lm in hand.landmarks:
        row.extend([lm.x, lm.y, lm.z])
    return row


def main():
    args = parse_args()
    dataset = []

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    with HandTracker(max_num_hands=1, min_detection_confidence=0.7, model_path=args.hand_model) as tracker:
        try:
            for label in args.labels:
                print(f"Ready to collect data for: {label}")
                print("Hold the sign in view. Press q to stop early.")
                time.sleep(args.ready_seconds)

                count = 0
                while count < args.samples:
                    ret, frame = cap.read()
                    if not ret:
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hand = tracker.detect(rgb_frame)

                    if hand is not None:
                        dataset.append(landmarks_to_row(hand) + [label])
                        count += 1
                        tracker.draw(frame, hand)

                    cv2.putText(
                        frame,
                        f"Collecting '{label}': {count}/{args.samples}",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow("NSL Data Collection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        raise KeyboardInterrupt
        except KeyboardInterrupt:
            print("Collection stopped by user.")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    if not dataset:
        raise RuntimeError("No hand landmarks were collected. Try better lighting or a different camera index.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")] + ["label"]
    pd.DataFrame(dataset, columns=columns).to_csv(output_path, index=False)
    print(f"Dataset saved successfully as '{output_path}' with {len(dataset)} samples.")


if __name__ == "__main__":
    main()
