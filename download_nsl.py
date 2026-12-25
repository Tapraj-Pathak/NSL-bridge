#!/usr/bin/env python3
"""
NSL (Nepali Sign Language) Video Downloader
Downloads all available sign videos from deafnepal.org.np

Requirements:
    pip install playwright requests tqdm
    playwright install chromium

Usage:
    python download_nsl.py
    python download_nsl.py --start 1 --end 500        # partial range
    python download_nsl.py --workers 5                 # parallel downloads
    python download_nsl.py --no-browser                # skip browser, use requests only (faster but may miss JS-rendered pages)
"""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_URL = "https://deafnepal.org.np/nsl/sign.html?sign_id={sign_id}"
VIDEO_PATTERN = re.compile(
    r'https://media\.publit\.io/file/SignVideo/[^"\'>\s]+'
)
OUTPUT_DIR = Path("sample_videos")
LOG_FILE = Path("download_log.json")
FAILED_FILE = Path("failed_ids.txt")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def sign_id_str(n: int) -> str:
    return str(n).zfill(4)


def video_filename(video_url: str) -> str:
    """Derive a safe filename from the video URL."""
    path = urlparse(video_url).path          # /file/SignVideo/Person/Word.mp4
    parts = path.split("/")                  # ['', 'file', 'SignVideo', 'Person', 'Word.mp4']
    if len(parts) >= 5:
        person = parts[-2]
        word   = parts[-1]
        return f"{person}__{word}"           # Person__Word.mp4
    return path.replace("/", "_").lstrip("_")


def download_video(video_url: str, dest: Path, chunk_size: int = 1 << 16) -> bool:
    """Stream-download a video file. Returns True on success."""
    try:
        r = requests.get(video_url, headers=HEADERS, stream=True, timeout=30)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"  ✗ Download failed for {video_url}: {e}")
        return False


# ── Browser-based scraping (handles JS-rendered pages) ───────────────────────

async def fetch_video_url_browser(page, sign_id: str) -> str | None:
    """
    Navigate to the sign page and wait for the video element to appear.
    Returns the video URL or None if not found.
    """
    url = BASE_URL.format(sign_id=sign_id)
    video_url = None

    # Intercept network requests to catch the video URL early
    intercepted = []

    def handle_request(request):
        if "publit.io" in request.url and ".mp4" in request.url:
            intercepted.append(request.url)

    page.on("request", handle_request)

    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=20_000)
        # Wait up to 8s for a video element or a publit.io request
        for _ in range(40):
            if intercepted:
                video_url = intercepted[0]
                break
            # Also check DOM
            src = await page.evaluate("""
                () => {
                    const v = document.querySelector('video source, video');
                    return v ? (v.src || v.getAttribute('src') || '') : '';
                }
            """)
            if src and "publit.io" in src:
                video_url = src
                break
            # Check all text for the pattern
            content = await page.content()
            m = VIDEO_PATTERN.search(content)
            if m:
                video_url = m.group(0)
                break
            await asyncio.sleep(0.2)
    except Exception as e:
        print(f"  ⚠ Browser error for {sign_id}: {e}")
    finally:
        page.remove_listener("request", handle_request)

    return video_url


# ── Requests-based scraping (fast, no JS) ────────────────────────────────────

def fetch_video_url_requests(sign_id: str) -> str | None:
    """
    Fetch the page HTML with requests and regex-search for the video URL.
    Works only if the URL is embedded in static HTML / inline script tags.
    """
    url = BASE_URL.format(sign_id=sign_id)
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        m = VIDEO_PATTERN.search(r.text)
        return m.group(0) if m else None
    except Exception:
        return None


# ── Main loop ─────────────────────────────────────────────────────────────────

async def run(start: int, end: int, workers: int, use_browser: bool, skip_existing: bool):
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load existing log
    log: dict[str, dict] = {}
    if LOG_FILE.exists():
        with open(LOG_FILE) as f:
            log = json.load(f)

    failed: list[str] = []
    downloaded = 0
    skipped = 0
    not_found = 0

    ids = [sign_id_str(n) for n in range(start, end + 1)]

    if use_browser:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            # Use a pool of pages for parallelism
            semaphore = asyncio.Semaphore(workers)

            async def process_one(sign_id: str):
                nonlocal downloaded, skipped, not_found

                async with semaphore:
                    # Skip already downloaded
                    if sign_id in log and log[sign_id].get("status") == "ok":
                        if skip_existing:
                            skipped += 1
                            return
                    
                    page = await browser.new_page()
                    try:
                        video_url = await fetch_video_url_browser(page, sign_id)
                    finally:
                        await page.close()

                    if not video_url:
                        not_found += 1
                        log[sign_id] = {"status": "not_found"}
                        failed.append(sign_id)
                        return

                    filename = video_filename(video_url)
                    dest = OUTPUT_DIR / filename
                    if skip_existing and dest.exists() and dest.stat().st_size > 0:
                        skipped += 1
                        log[sign_id] = {"status": "ok", "url": video_url, "file": str(dest)}
                        return

                    print(f"  ↓ [{sign_id}] {filename}")
                    ok = download_video(video_url, dest)
                    if ok:
                        downloaded += 1
                        log[sign_id] = {"status": "ok", "url": video_url, "file": str(dest)}
                    else:
                        failed.append(sign_id)
                        log[sign_id] = {"status": "download_failed", "url": video_url}

            tasks = [process_one(sid) for sid in ids]
            for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Signs"):
                await coro

            await browser.close()

    else:
        # Requests mode — sequential (or use ThreadPoolExecutor for speed)
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def process_one(sign_id: str):
            nonlocal downloaded, skipped, not_found

            if sign_id in log and log[sign_id].get("status") == "ok" and skip_existing:
                return sign_id, "skipped", None, None

            video_url = fetch_video_url_requests(sign_id)
            if not video_url:
                return sign_id, "not_found", None, None

            filename = video_filename(video_url)
            dest = OUTPUT_DIR / filename
            if skip_existing and dest.exists() and dest.stat().st_size > 0:
                return sign_id, "skipped", video_url, str(dest)

            ok = download_video(video_url, dest)
            status = "ok" if ok else "download_failed"
            return sign_id, status, video_url, str(dest)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(process_one, sid): sid for sid in ids}
            for future in tqdm(as_completed(futures), total=len(ids), desc="Signs"):
                sign_id, status, video_url, filepath = future.result()
                if status == "ok":
                    downloaded += 1
                    log[sign_id] = {"status": "ok", "url": video_url, "file": filepath}
                    print(f"  ✓ [{sign_id}] {Path(filepath).name}")
                elif status == "skipped":
                    skipped += 1
                    if video_url:
                        log[sign_id] = {"status": "ok", "url": video_url, "file": filepath}
                elif status == "not_found":
                    not_found += 1
                    failed.append(sign_id)
                    log[sign_id] = {"status": "not_found"}
                else:
                    failed.append(sign_id)
                    log[sign_id] = {"status": status, "url": video_url}

    # Save log & failed list
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    if failed:
        with open(FAILED_FILE, "w") as f:
            f.write("\n".join(failed))
        print(f"\n⚠  {len(failed)} failed IDs saved to {FAILED_FILE}")

    print(f"\n{'─'*40}")
    print(f"✓ Downloaded : {downloaded}")
    print(f"⊘ Skipped    : {skipped}")
    print(f"✗ Not found  : {not_found}")
    print(f"✗ Failed     : {len(failed) - not_found}")
    print(f"Output dir   : {OUTPUT_DIR.resolve()}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download NSL sign videos from deafnepal.org.np")
    parser.add_argument("--start",        type=int,  default=1,     help="First sign_id (default: 1)")
    parser.add_argument("--end",          type=int,  default=9999,  help="Last sign_id (default: 9999)")
    parser.add_argument("--workers",      type=int,  default=4,     help="Parallel workers (default: 4)")
    parser.add_argument("--no-browser",   action="store_true",      help="Use requests instead of Playwright (faster, may miss JS-rendered pages)")
    parser.add_argument("--no-skip",      action="store_true",      help="Re-download even if file exists")
    args = parser.parse_args()

    print(f"NSL Downloader — IDs {args.start:04d} to {args.end:04d}")
    print(f"Mode    : {'requests (fast)' if args.no_browser else 'Playwright (JS-rendered)'}")
    print(f"Workers : {args.workers}")
    print(f"Output  : {OUTPUT_DIR}/\n")

    asyncio.run(run(
        start=args.start,
        end=args.end,
        workers=args.workers,
        use_browser=not args.no_browser,
        skip_existing=not args.no_skip,
    ))


if __name__ == "__main__":
    main()