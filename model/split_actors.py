"""Arrange the RAVDESS face crops as train/ and test/ using links.

The split is by person, fixed before any training, so the test set only has
people the model has never seen. Odd actor numbers are male, even are female.
"""
import argparse
import shutil
from pathlib import Path

SPLITS = {"train": range(1, 19), "test": range(19, 25)}


def split(faces: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    for name, actors in SPLITS.items():
        for actor in actors:
            images = sorted((faces / f"actor_{actor:02d}").glob("*/*.png"))
            if not images:
                raise SystemExit(f"No images for actor {actor}")
            for image in images:
                target = out / name / image.parent.name / image.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(image.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work
    split(work / "faces", work / "split")
