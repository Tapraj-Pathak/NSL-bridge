#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsl_hands import HandTracker
import cv2

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

video_folder = Path('sample_videos')
videos = sorted([p for p in video_folder.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
if not videos:
    raise SystemExit('No videos found in sample_videos')
first = videos[0]
print('Using', first)

rows = []
with HandTracker(max_num_hands=1, min_detection_confidence=0.7, model_path='models/hand_landmarker.task') as tracker:
    cap = cv2.VideoCapture(str(first))
    count = 0
    while count < 20:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand = tracker.detect(rgb)
        if hand is not None:
            row = []
            for lm in hand.landmarks:
                row.extend([lm.x, lm.y, lm.z])
            rows.append(row + [first.stem])
            count += 1
    cap.release()

if not rows:
    raise SystemExit('No hand landmarks found in first video')
cols = [f"{axis}{i}" for i in range(21) for axis in ("x","y","z")] + ['label']
pd.DataFrame(rows, columns=cols).to_csv('nsl_dataset.csv', index=False)
print('Wrote nsl_dataset.csv with', len(rows), 'rows')
