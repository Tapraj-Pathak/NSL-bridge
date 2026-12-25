# Nepali Sign Language Prototype

This folder contains a webcam-based Nepali Sign Language prototype.

## Files

- `requirements.txt`: packages to install.
- `nsl_hands.py`: MediaPipe compatibility helper. It supports both old `mp.solutions` and newer `mp.tasks` versions.
- `collect_data.py`: records webcam MediaPipe hand landmarks into `nsl_dataset.csv`.
- `collect_from_videos.py`: records MediaPipe hand landmarks from videos named like `word_name.mp4`.
- `train_model.py`: trains a Random Forest classifier and saves `nsl_model.pkl`.
- `translate_live.py`: opens your webcam, draws hand landmarks, and shows the predicted sign.

## 1. Install packages

Open Terminal or PowerShell in this folder and run:

```powershell
python -m pip install -r requirements.txt
```

If pip is missing, run:

```powershell
python -m ensurepip --upgrade
python -m pip install --upgrade pip
```

## 2. Collect data

Romanized labels are easiest:

```powershell
python collect_data.py --labels Namaste Ka Kha Ga --samples 100
```

The first run on newer MediaPipe may download `models/hand_landmarker.task`. That only happens once.

You can also use Devanagari labels if your terminal supports them:

```powershell
python collect_data.py --labels नमस्ते क ख ग --samples 100
```

Hold each sign when prompted. Press `q` in the camera window to stop early.

## 2b. Or collect data from videos

Create a folder named `Sample_Videos` in this project folder. Put videos in it using the sign as the filename, for example:

```text
Sample_Videos/
  Namaste.mp4
  Ka.mp4
  Kha.mp4
  Ga.mp4
```

Then run:

```powershell
python collect_from_videos.py --video-folder Sample_Videos --output nsl_dataset.csv
```

If detection misses too many frames, try:

```powershell
python collect_from_videos.py --video-folder Sample_Videos --frame-step 1 --preview
```

## 3. Train the model

```powershell
python train_model.py --dataset nsl_dataset.csv --model nsl_model.pkl
```

## 4. Run live translation

```powershell
python translate_live.py --model nsl_model.pkl
```

For real Devanagari text on screen, use a Devanagari font:

```powershell
python translate_live.py --model nsl_model.pkl --font "C:\Windows\Fonts\Nirmala.ttf"
```

## Tips

- Use bright lighting and a plain background.
- Collect samples from slightly different hand positions and distances.
- Static signs work well with this approach. Moving phrases need a sequence model such as an LSTM.
