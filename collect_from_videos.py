import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from nsl_hands import HandTracker


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_args():
    parser = argparse.ArgumentParser(description="Collect landmark sequences from videos for LSTM/DTW.")
    parser.add_argument("--video-folder", default="sample_videos")
    parser.add_argument("--output", default="nsl_sequences.npz")
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--label-from", choices=["stem", "signerid"], default="stem",
                        help="signerid strips leading S{n}_ prefix from filename")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--hand-model", default="models/hand_landmarker.task")
    return parser.parse_args()


def get_label(path, label_from):
    stem = path.stem
    if label_from == "signerid":
        stem = re.sub(r'^S\d+_', '', stem)
    return stem


def extract_sequence(video_path, tracker, max_frames):
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    def hand_row(hand):
        row = []
        for lm in hand.landmarks:
            row.extend([lm.x, lm.y, lm.z])
        return row

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = tracker.detect(rgb)
        h0 = hand_row(hands[0]) if hands else [0.0] * 63
        h1 = hand_row(hands[1]) if len(hands) > 1 else [0.0] * 63
        frames.append(h0 + h1)
    cap.release()

    if not frames:
        return None

    arr = np.array(frames, dtype=np.float32)
    if len(arr) >= max_frames:
        arr = arr[:max_frames]
    else:
        pad = np.zeros((max_frames - len(arr), arr.shape[1]), dtype=np.float32)
        arr = np.vstack([arr, pad])
    return arr


def save_checkpoint(out_path, sequences, labels, label_map, done):
    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    np.savez(out_path, X=X, y=y)
    with open(Path(out_path).with_suffix(".json"), "w") as f:
        json.dump({v: k for k, v in label_map.items()}, f, indent=2, ensure_ascii=False)
    Path(out_path).with_suffix(".done").write_text("\n".join(done))


def load_checkpoint(out_path):
    out_path = Path(out_path)
    label_path = out_path.with_suffix(".json")
    done_path = out_path.with_suffix(".done")
    if not out_path.exists():
        return [], [], {}, set()
    data = np.load(out_path)
    sequences = list(data["X"])
    labels = list(data["y"].astype(np.int64))
    with open(label_path) as f:
        index_to_label = json.load(f)
    label_map = {v: int(k) for k, v in index_to_label.items()}
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()
    print(f"Resuming: {len(sequences)} sequences, {len(done)} videos already done.")
    return sequences, labels, label_map, done


def main():
    args = parse_args()
    video_folder = Path(args.video_folder)

    if args.recursive:
        videos = sorted(p for p in video_folder.rglob("*")
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    else:
        videos = sorted(p for p in video_folder.iterdir()
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)

    if args.max_videos:
        videos = videos[:args.max_videos]

    print(f"Found {len(videos)} videos.")

    sequences, labels, label_map, done = load_checkpoint(args.output)
    processed = 0

    with HandTracker(max_num_hands=2, min_detection_confidence=0.5, model_path=args.hand_model) as tracker:
        for i, video_path in enumerate(videos):
            if str(video_path) in done:
                continue

            label = get_label(video_path, args.label_from)
            seq = extract_sequence(video_path, tracker, args.max_frames)

            if seq is None:
                print(f"  [{i+1}/{len(videos)}] skipped (no frames): {video_path.name}")
            else:
                if label not in label_map:
                    label_map[label] = len(label_map)
                sequences.append(seq)
                labels.append(label_map[label])
                print(f"  [{i+1}/{len(videos)}] {video_path.name} -> '{label}'")

            done.add(str(video_path))
            processed += 1

            if processed % args.checkpoint_every == 0:
                save_checkpoint(args.output, sequences, labels, label_map, done)
                print(f"  checkpoint saved ({len(sequences)} sequences)")

    save_checkpoint(args.output, sequences, labels, label_map, done)
    X = np.array(sequences, dtype=np.float32)
    print(f"\nDone. {len(sequences)} sequences -> {args.output}")
    print(f"Shape: {X.shape}  ({len(label_map)} classes)")


if __name__ == "__main__":
    main()
