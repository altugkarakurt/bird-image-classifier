from __future__ import annotations

import csv
import json
import secrets
from pathlib import Path

from PIL import Image

"""--------------------------------------------------------------------
    PARAMETERS
--------------------------------------------------------------------"""
ROOT_DIR = Path("../data")
ANNOTATIONS_DIR = ROOT_DIR / "annotations"
TARGET_SIZE = (240, 240)

"""--------------------------------------------------------------------
    UTIL FUNCTIONS
--------------------------------------------------------------------"""
# Resizes all PNG images saved in ./data to a standard 240x240 size
def resize_images(
    root_dir: Path = ROOT_DIR,
    size: tuple[int, int]=TARGET_SIZE
) -> None:
    for path in root_dir.rglob("*.png"):
        if not path.is_file():
            continue

        with Image.open(path) as img:
            resized = img.resize(size, resample=Image.Resampling.LANCZOS)

            # Saving to temp file first to prevent data loss in case
            # of a crash or interrupt            
            temp_path = path.with_suffix(".tmp.png")
            resized.save(temp_path, format="PNG", optimize=True)
        temp_path.replace(path)
    print(f"All png images under {ROOT_DIR} are"
          f"resized to {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

# Renames all images to unique random IDs and generates annotations
# that are used for PyTorch Dataset object wrapper
def rename_and_index(data_dir: Path = ROOT_DIR) -> list[dict[str, str]]:
    class_dirs = sorted(
        p for p in data_dir.iterdir()
        if p.is_dir() and p.name != "annotations"
    )
    classes = [p.name for p in class_dirs]
    label_to_idx = {name: idx for idx, name in enumerate(classes)}

    used_ids: set[str] = set()
    records: list[dict[str, str]] = []

    # Two-phase rename prevents collisions if a random ID ever matches
    # an existing name
    pending: list[tuple[Path, Path, str, int]] = []
    for class_dir in class_dirs:
        label = class_dir.name
        label_idx = label_to_idx[label]
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".png"
        )
        for src in files:
            while True:
                candidate = secrets.token_hex(8)
                if candidate not in used_ids:
                    used_ids.add(candidate)
                    uid = candidate
                    break

            tmp_path = class_dir / f".tmp_{uid}.png"
            final_path = class_dir / f"{uid}.png"
            pending.append((src, tmp_path, label, label_idx))
            records.append(
                {
                    "id": uid,
                    "rel_path": str(final_path.relative_to(data_dir)),
                    "label": label,
                    "label_idx": str(label_idx),
                }
            )

    staged: list[tuple[Path, Path]] = []
    for src, tmp_path, _, _ in pending:
        src.rename(tmp_path)
        staged.append((tmp_path, tmp_path.parent / tmp_path.name.removeprefix(".tmp_")))

    for tmp_path, final_path in staged:
        tmp_path.rename(final_path)

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = ANNOTATIONS_DIR / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "rel_path", "label", "label_idx"]
        )
        writer.writeheader()
        writer.writerows(records)

    meta_path = ANNOTATIONS_DIR / "label_map.json"
    meta_path.write_text(
        json.dumps({"classes": classes, "label_to_idx": label_to_idx}, indent=2),
        encoding="utf-8",
    )

    print("Renamed and annotated all images.")


if __name__ == "__main__":
    # resize_images(ROOT_DIR)
    rename_and_index()
