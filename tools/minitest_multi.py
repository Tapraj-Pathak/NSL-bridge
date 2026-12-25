#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from nsl_hands import HandTracker
import cv2

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

video_folder = Path('sample_videos')
videos = sorted([p for p in video_folder.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
if not videos:
    raise SystemExit('No videos found in sample_videos')

rows = []
max_videos = min(30, len(videos))
with HandTracker(max_num_hands=1, min_detection_confidence=0.7, model_path='models/hand_landmarker.task') as tracker:
    for vid in videos[:max_videos]:
        cap = cv2.VideoCapture(str(vid))
        frame_idx = 0
        saved = 0
        while saved < 10:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % 3 != 0:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand = tracker.detect(rgb)
            if hand is not None:
                row = []
                for lm in hand.landmarks:
                    row.extend([lm.x, lm.y, lm.z])
                rows.append(row + [vid.stem])
                saved += 1
        cap.release()

if not rows:
    raise SystemExit('No hand landmarks found')
cols = [f"{axis}{i}" for i in range(21) for axis in ("x","y","z")] + ['label']
pd.DataFrame(rows, columns=cols).to_csv('nsl_dataset.csv', index=False)
print('Wrote nsl_dataset.csv with', len(rows), 'rows from', max_videos, 'videos')
