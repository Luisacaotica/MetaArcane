"""Offline paint alignment study. Never used by the studio or shipping assets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import cage
from portrait import portrait


def study(*args):
    base = cv2.imdecode(np.frombuffer(portrait(*args), "uint8"), 1)
    ref = cv2.imread("ref3dmodel/skin.jpg")
    if ref is None:
        raise FileNotFoundError("ref3dmodel/skin.jpg")
    y, x = np.mgrid[:1024, :1024]
    x = x / 51.2 - 10
    y = 12.5 - y / 40.96
    u = 1005 + x * np.interp(y, [-8, -7, -4, 0, 3], [46, 45, 56, 56, 56])
    v = np.interp(
        y, [-12, -9, -7, -4.6, -3, 0, 2, 9], [1140, 1010, 915, 804, 741, 616, 529, 200]
    )
    sample = cv2.remap(ref, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR)
    mask = (
        np.clip((7 - abs(x)) / 2, 0, 1)
        * np.clip((y + 11) / 2, 0, 1)
        * np.clip((7 - y) / 3, 0, 1)
    )[:, :, None]
    base[:, :1024] = (
        base[:, :1024] * (1 - mask)
        + np.minimum(255, sample * [1.62, 1.42, 1.09]) * mask
    )
    return cv2.imencode(".png", base)[1].tobytes()


if __name__ == "__main__":
    cage.portrait = study
    Path("local/skin-study.glb").write_bytes(
        cage.build({"cut": "Bare", "skin": "eab39d"})
    )
