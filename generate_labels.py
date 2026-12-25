#!/usr/bin/env python3
"""Watcher that extracts English tokens from video filenames and writes
`video_labels.json` with optional Nepali translations using `googletrans`.
"""

import argparse
import json
import re
import time
from pathlib import Path

import importlib.util
HAS_GOOGLETRANS = importlib.util.find_spec("googletrans") is not None


def parse_english(filename: str) -> str:
    name = Path(filename).name
    if "__" in name:
        token = name.split("__", 1)[1]
    else:
        token = name
    token = token.rsplit('.', 1)[0]
    token = token.replace('_', ' ').replace('-', ' ')
    token = re.sub(r'\bcopy\b', '', token, flags=re.IGNORECASE)
    token = re.sub(r'\s+', ' ', token).strip()
    return token


def load_labels(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            return {}
    return {}


def atomic_write(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def translate_text(translator, text: str) -> str:
    if not HAS_GOOGLETRANS or translator is None:
        return text
    try:
        # Some versions of googletrans expose async translate; to avoid
        # event-loop issues call a short subprocess using the venv Python
        import subprocess, sys, shlex

        try:
            code = (
                "from googletrans import Translator;"
                "t=Translator();"
                "r=t.translate(\"" + text.replace('"', '\\"') + "\", src='en', dest='ne');"
                "print(r.text)"
            )
            proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            if out:
                return out
        except Exception:
            pass
        # fallback: attempt direct call (may be sync)
        try:
            res = translator.translate(text, dest='ne')
            return getattr(res, 'text', text)
        except Exception:
            return text
    except Exception:
        return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='sample_videos')
    p.add_argument('--out', default='video_labels.json')
    p.add_argument('--interval', type=float, default=10.0)
    args = p.parse_args()

    videos_dir = Path(args.dir)
    out_path = Path(args.out)
    videos_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(out_path)
    # Avoid instantiating Translator in-process (some builds expose async API).
    translator = None

    while True:
        mp4s = sorted([p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() == '.mp4'])
        changed = False
        for mp4 in mp4s:
            name = mp4.name
            if name in labels:
                continue
            eng = parse_english(name)
            nep = translate_text(translator, eng)
            labels[name] = {'english': eng, 'nepali': nep}
            changed = True
        if changed:
            try:
                atomic_write(out_path, labels)
            except Exception:
                pass
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
