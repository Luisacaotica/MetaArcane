"""Compare the lower facial outline in the two rows of qa/hero.cjs."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image


def measure(path):
    im = np.asarray(Image.open(path).convert("L"))
    if im.shape != (560, 1680):
        raise ValueError("Expected two rows of six 280px views")
    front, profile = [
        (im[:, x : x + 280] < 128).reshape(2, 280, 280) for x in (1120, 1400)
    ]
    if not front[:, 190:245].any(-1).all() or not profile[:, 100:245].any(-1).all():
        raise ValueError("Incomplete silhouette")
    # Omit ear tips and neck. Profile faces left. Register depth to the
    # forehead so translation along the viewing axis is not a nose error.
    widths = front[:, 190:245].sum(-1)
    edge = profile.argmax(-1)
    registered = edge - np.median(edge[:, 100:120], axis=1)[:, None]

    def mae(a):
        return round(float(abs(a[0] - a[1]).mean()), 2)

    return dict(
        front_lower_width=mae(widths),
        nose_profile=mae(registered[:, 140:181]),
        mouth_chin_profile=mae(registered[:, 181:245]),
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(Path(arg), measure(arg))
