"""Download a 4-class tomato leaf disease subset (50-60 images per class) from
PlantVillage using curl parallel keep-alive connections, verify images, and
organize into an 80/20 train/test split.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image

REPO = "spMohanty/PlantVillage-Dataset"
BRANCH = "master"
TARGET_PER_CLASS = 60
MIN_PER_CLASS = 40
TRAIN_RATIO = 0.8
SEED = 42
MAX_DOWNLOAD_SECONDS = 120

CLASS_MAPPING = {
    "Healthy": "Tomato___healthy",
    "Early_Blight": "Tomato___Early_blight",
    "Late_Blight": "Tomato___Late_blight",
    "Bacterial_Spot": "Tomato___Bacterial_spot",
}

DISPLAY_NAMES = {
    "Healthy": "Healthy",
    "Early_Blight": "Early Blight",
    "Late_Blight": "Late Blight",
    "Bacterial_Spot": "Bacterial Spot",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
INDEX_CACHE = DATA_DIR / "folder_cache.json"


def get_cached_or_list_files(gh_cls: str) -> list[str]:
    cache: dict[str, list[str]] = {}
    if INDEX_CACHE.exists():
        cache = json.loads(INDEX_CACHE.read_text(encoding="utf-8"))
    if gh_cls in cache and len(cache[gh_cls]) >= TARGET_PER_CLASS:
        return cache[gh_cls]

    url = f"https://github.com/{REPO}/tree/{BRANCH}/raw/color/{gh_cls}"
    resp = requests.get(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
            "X-Requested-With": "XMLHttpRequest",
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    pattern = re.compile(rf"{re.escape(gh_cls)}/([^\"'<>\\]+\.(?:jpg|jpeg|png))", re.IGNORECASE)
    files = sorted(set(pattern.findall(resp.text)))
    cache[gh_cls] = files
    INDEX_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return files


def is_valid_image(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        path.unlink(missing_ok=True)
        return False


def download_batch_with_curl(tasks: list[tuple[str, str, Path]], timeout_sec: int) -> None:
    if not tasks:
        return
    cfg_path = DATA_DIR / "_curl_batch.txt"
    lines: list[str] = []
    for gh_cls, fname, dest in tasks:
        url = f"https://cdn.jsdelivr.net/gh/{REPO}@{BRANCH}/raw/color/{gh_cls}/{quote(fname)}"
        dest_str = str(dest).replace("\\", "/")
        lines.append(f'url = "{url}"')
        lines.append(f'output = "{dest_str}"')
    cfg_path.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        "curl.exe",
        "-s",
        "-L",
        "-f",
        "-Z",
        "--parallel-max",
        "6",
        "--connect-timeout",
        "10",
        "--max-time",
        "20",
        "-K",
        str(cfg_path),
    ]
    try:
        subprocess.run(cmd, timeout=max(10, timeout_sec), check=False)
    except subprocess.TimeoutExpired:
        pass
    finally:
        cfg_path.unlink(missing_ok=True)


def split_and_save(collected: dict[str, list[Path]]) -> None:
    rng = random.Random(SEED)
    summary: dict[str, dict[str, int]] = {}

    for local_cls, paths in collected.items():
        files = sorted(paths)[:TARGET_PER_CLASS]
        rng.shuffle(files)

        split_idx = int(len(files) * TRAIN_RATIO)
        train_files = files[:split_idx]
        test_files = files[split_idx:]

        cls_train_dir = TRAIN_DIR / local_cls
        cls_test_dir = TEST_DIR / local_cls
        for d in (cls_train_dir, cls_test_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        for src in train_files:
            shutil.copy2(src, cls_train_dir / src.name)
        for src in test_files:
            shutil.copy2(src, cls_test_dir / src.name)

        summary[local_cls] = {
            "total": len(files),
            "train": len(train_files),
            "test": len(test_files),
        }
        print(f"Organized {DISPLAY_NAMES[local_cls]}: total={len(files)}, train={len(train_files)}, test={len(test_files)}")

    manifest = {
        "source": f"https://github.com/{REPO} (via cdn.jsdelivr.net)",
        "classes": DISPLAY_NAMES,
        "train_ratio": TRAIN_RATIO,
        "seed": SEED,
        "counts": summary,
    }
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("\nDataset ready! Saved manifest to data/dataset_manifest.json.")


def prepare_dataset() -> None:
    for folder in (RAW_DIR, TRAIN_DIR, TEST_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    deadline = time.time() + MAX_DOWNLOAD_SECONDS
    queues: dict[str, list[str]] = {}
    collected: dict[str, list[Path]] = {}

    for local_cls, gh_cls in CLASS_MAPPING.items():
        cls_raw_dir = RAW_DIR / local_cls
        cls_raw_dir.mkdir(parents=True, exist_ok=True)
        valid_existing = sorted(
            p for p in cls_raw_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and is_valid_image(p)
        )
        collected[local_cls] = valid_existing[:TARGET_PER_CLASS]
        files = get_cached_or_list_files(gh_cls)
        rng.shuffle(files)
        existing_names = {p.name for p in collected[local_cls]}
        queues[local_cls] = [f for f in files if f not in existing_names]
        print(f"[{DISPLAY_NAMES[local_cls]}] Valid cached={len(collected[local_cls])}, Listed={len(files)}")

    round_num = 0
    while time.time() < deadline:
        tasks: list[tuple[str, str, Path, str]] = []
        for local_cls, gh_cls in CLASS_MAPPING.items():
            needed = TARGET_PER_CLASS - len(collected[local_cls])
            if needed <= 0:
                continue
            take = min(needed + 6, len(queues[local_cls]))
            for _ in range(take):
                fname = queues[local_cls].pop(0)
                tasks.append((local_cls, gh_cls, RAW_DIR / local_cls / fname, fname))

        if not tasks:
            break

        round_num += 1
        remaining_sec = int(max(10, deadline - time.time()))
        print(f"Round {round_num}: downloading {len(tasks)} images via curl (timeout {remaining_sec}s)...")
        download_batch_with_curl([(gh_cls, fname, dest) for _, gh_cls, dest, fname in tasks], remaining_sec)

        for local_cls, _, dest, _ in tasks:
            if len(collected[local_cls]) < TARGET_PER_CLASS and is_valid_image(dest):
                if dest not in collected[local_cls]:
                    collected[local_cls].append(dest)

        counts_str = ", ".join(f"{DISPLAY_NAMES[k]}={len(v)}" for k, v in collected.items())
        print(f"After round {round_num}: {counts_str}")

        if all(len(v) >= TARGET_PER_CLASS for v in collected.values()):
            break

    for local_cls, paths in collected.items():
        if len(paths) < MIN_PER_CLASS:
            raise RuntimeError(
                f"Downloaded only {len(paths)} images for {local_cls} (need >= {MIN_PER_CLASS})."
            )

    split_and_save(collected)


if __name__ == "__main__":
    prepare_dataset()
