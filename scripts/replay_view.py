"""Play a recording back: the hand's lines, dots and palm axes on black. Press q to quit"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from tracking.drawing import draw_hand
from tracking.recording import replay

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("recording", nargs="?", type=Path, help="recording file (default: the newest in recordings/)")
parser.add_argument("--width", type=int, default=1920, help="camera image width in pixels")
parser.add_argument("--height", type=int, default=1080, help="camera image height in pixels")
args = parser.parse_args()

path = args.recording or max(RECORDINGS_DIR.glob("*.npz"), default=None)
if path is None:
    raise SystemExit(f"No recordings in {RECORDINGS_DIR}")
print(f"Playing {path}")

for _, obs in replay(path):
    canvas = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    if obs is not None:
        draw_hand(canvas, obs)
    cv2.imshow("replay", canvas)
    if cv2.waitKey(1) == ord("q"):
        break

cv2.destroyAllWindows()
