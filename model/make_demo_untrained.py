"""Write an UNTRAINED model (random weights) so the app can be run.

Its predictions are meaningless. The output file is git-ignored on purpose.
"""
from pathlib import Path

from emotion_cnn import build_model
from export import export_tflite

if __name__ == "__main__":
    path = Path(__file__).parent.parent / "app" / "assets" / "demo_untrained.tflite"
    export_tflite(build_model(), path)
    print(f"Wrote UNTRAINED model: {path} ({path.stat().st_size} bytes)")
