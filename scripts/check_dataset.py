"""Validate the local PlantVillage folder structure before CNN training."""
from __future__ import annotations

import argparse
from pathlib import Path

CLASS_NAMES = [
    "Pepper,_bell___Bacterial_spot",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that all seven supported PlantVillage classes contain images."
    )
    parser.add_argument("--data-dir", default="data/PlantVillage")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"ERROR: Dataset folder does not exist: {data_dir.resolve()}")
        print("Create it and place the seven class folders listed in README.md inside it.")
        return 1

    print(f"Checking dataset: {data_dir.resolve()}\n")
    problems = []
    total = 0

    for class_name in CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            print(f"MISSING  {class_name}")
            problems.append(f"Missing folder: {class_name}")
            continue

        count = sum(
            1 for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        total += count
        status = "OK" if count else "EMPTY"
        print(f"{status:6}  {class_name}: {count} image(s)")
        if count == 0:
            problems.append(f"No supported images in: {class_name}")
        elif count < 10:
            print("        WARNING: Very few images; model training may be unreliable.")

    print(f"\nTotal supported images: {total}")
    if problems:
        print("\nDataset check FAILED:")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print("\nDataset folder check PASSED. You can start CNN training.")
    print("Note: This checks folder structure and file extensions, not image quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
