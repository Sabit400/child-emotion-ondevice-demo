"""Download RAVDESS one actor at a time and keep only 48x48 face crops.

RAVDESS: https://zenodo.org/record/1188976 (CC BY-NC-SA 4.0, adult actors).
Each zip (about 0.5 GB) is checked, processed and deleted before the next one.
Safe to stop and restart: finished actors are skipped. macOS only.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/1188976"
EMOTIONS = {"02": "calm", "03": "happy", "04": "sad", "05": "angry"}
# video-only, speech, emotion, intensity, statement, repetition, actor
CLIP = re.compile(r"(?:.*/)?(02-01-(0[2-5])-\d\d-\d\d-\d\d-(\d\d)\.mp4)")


def md5(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def prepare(actor: int, files: dict, work: Path, tool: Path, frames: int) -> None:
    done = work / "faces" / f"actor_{actor:02d}"
    if done.exists():
        return
    name = f"Video_Speech_Actor_{actor:02d}.zip"
    temp = work / "temp-download"
    temp.mkdir(exist_ok=True)
    archive = temp / name
    subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-C", "-",
                    "-o", archive, files[name]["links"]["self"]], check=True)
    if md5(archive) != files[name]["checksum"].removeprefix("md5:"):
        archive.unlink()
        raise RuntimeError(f"{name}: checksum mismatch, deleted; run again")
    partial = temp / f"faces_{actor:02d}"
    shutil.rmtree(partial, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=temp) as clips, zipfile.ZipFile(archive) as z:
        by_label = {label: [] for label in EMOTIONS.values()}
        for member in z.namelist():
            match = CLIP.fullmatch(member)
            if match and int(match[3]) == actor:
                clip = Path(clips) / match[1]
                with z.open(member) as src, clip.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                by_label[EMOTIONS[match[2]]].append(clip)
        for label, paths in by_label.items():
            if len(paths) != 8:
                raise RuntimeError(f"{name}: expected 8 {label} clips, got {len(paths)}")
            out = partial / label
            out.mkdir(parents=True)
            result = subprocess.run([tool, out, str(frames), *paths], check=True,
                                    capture_output=True, text=True)
            print(f"actor {actor:02d} {label}: {result.stdout.strip()}", flush=True)
    done.parent.mkdir(exist_ok=True)
    partial.rename(done)
    archive.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--actors", type=int, nargs="+", default=list(range(1, 25)))
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    record = subprocess.run(["curl", "-fsSL", RECORD], check=True, capture_output=True)
    files = {f["key"]: f for f in json.loads(record.stdout)["files"]}
    with tempfile.TemporaryDirectory() as build:
        tool = Path(build) / "face_crops"
        source = Path(__file__).parent / "face_crops.swift"
        subprocess.run(["swiftc", "-O", source, "-o", tool], check=True)
        for actor in args.actors:
            prepare(actor, files, args.work, tool, args.frames)
    print("ALL DONE")
