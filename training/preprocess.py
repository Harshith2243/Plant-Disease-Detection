"""Split PlantVillage into dataset/train, validation and test (70/15/15)."""
import argparse, random, shutil
from pathlib import Path

CLASS_NAMES = [
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy",
]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/PlantVillage")
    parser.add_argument("--output", default="dataset")
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty. Delete it before splitting again.")

    files = {}
    for name in CLASS_NAMES:
        files[name] = sorted(p for p in (source / name).glob("*") if p.suffix.lower() in EXTENSIONS)
        if len(files[name]) < 10:
            raise SystemExit(f"Need at least 10 images in {source / name}")

    rng = random.Random(42)
    for name, paths in files.items():
        rng.shuffle(paths)
        a, b = int(len(paths) * 0.70), int(len(paths) * 0.85)
        for split, part in (("train", paths[:a]), ("validation", paths[a:b]), ("test", paths[b:])):
            target = output / split / name
            target.mkdir(parents=True, exist_ok=True)
            for path in part:
                shutil.copy2(path, target / path.name)
        print(f"{name}: {len(paths)} images")


if __name__ == "__main__":
    main()
