"""
Download spintronics / skyrmionics papers from arXiv.
"""
import os
import time
import requests
from config import PAPERS_DIR, ARXIV_PAPERS


def download_papers():
    """Download all papers listed in config.ARXIV_PAPERS."""
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": "RAG-Demo-Downloader/1.0 (academic research project)"
    }

    downloaded, skipped, failed = 0, 0, 0

    for arxiv_id, filename in ARXIV_PAPERS.items():
        filepath = PAPERS_DIR / filename

        if filepath.exists():
            print(f"  ⏭  Already exists: {filename}")
            skipped += 1
            continue

        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        print(f"  ⬇  Downloading: {filename} ({url})")

        try:
            resp = requests.get(url, headers=headers, timeout=60)
            resp.raise_for_status()

            if "application/pdf" not in resp.headers.get("Content-Type", ""):
                print(f"  ⚠  Warning: {filename} may not be a valid PDF")

            with open(filepath, "wb") as f:
                f.write(resp.content)

            size_mb = len(resp.content) / (1024 * 1024)
            print(f"  ✅  Saved: {filename} ({size_mb:.1f} MB)")
            downloaded += 1

        except requests.RequestException as e:
            print(f"  ❌  Failed: {filename} — {e}")
            failed += 1

        # Be polite to arXiv servers
        time.sleep(3)

    print(f"\nDone! Downloaded: {downloaded} | Skipped: {skipped} | Failed: {failed}")
    print(f"Papers directory: {PAPERS_DIR}")


if __name__ == "__main__":
    print("=" * 60)
    print("  arXiv Paper Downloader — Spintronics & Skyrmionics")
    print("=" * 60)
    download_papers()
