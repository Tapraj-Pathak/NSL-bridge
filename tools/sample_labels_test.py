#!/usr/bin/env python3
import json, re, subprocess, sys
from pathlib import Path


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


def translate_subprocess(text: str) -> str:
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
    return text


def atomic_write(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    basedir = Path('sample_videos')
    out = Path('video_labels.json')
    mp4s = sorted([p for p in basedir.iterdir() if p.is_file() and p.suffix.lower()=='.mp4'])
    selected = mp4s[:5]
    labels = {}
    for p in selected:
        name = p.name
        eng = parse_english(name)
        nep = translate_subprocess(eng)
        labels[name] = {'english': eng, 'nepali': nep}
    atomic_write(out, labels)
    print(f'Wrote {len(labels)} entries to {out}')


if __name__ == '__main__':
    main()
