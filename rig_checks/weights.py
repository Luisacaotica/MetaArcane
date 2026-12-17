"""Bind the welded cage. Stable source masks govern weights; live morphs offset joint pivots."""

import numpy as np


def ramp(value):
    v = np.clip(value, 0, 1)
    return v * v * (3 - 2 * v)


def rig(p, Y, refine=True):
    from cage import REST, average, cut

    x, y, z = REST.T
    a = abs(x)
    bones = {}

    def bone(name, parent, X, h, Z):
        # Follow local offsets, including height, shoulder width and neck compression.
        d2 = (x - X) ** 2 + (y - h) ** 2 + (z - Z) ** 2
        near = np.argpartition(d2, 40)[:40]
        delta = np.average(p[near] - REST[near], axis=0, weights=1 / (1 + d2[near]))
        bones[name] = (parent, ([X, h, Z] + delta).tolist())

    bone("Hips", None, 0, -74, 0)
    bone("Spine", "Hips", 0, -59, 1)
    bone("Chest", "Spine", 0, -39, 0)
    bone("Neck", "Chest", 0, -20, -2)
    bone("Head", "Neck", 0, -10, -1)
    for side, sign in [("R", -1), ("L", 1)]:
        bone("UpperArm" + side, "Chest", sign * 18, -26, -2)
        bone("Forearm" + side, "UpperArm" + side, sign * 31, -44, 1.3)
        bone("Hand" + side, "Forearm" + side, sign * 42, -55, 16)
        bone("Thigh" + side, "Hips", sign * 8, -80, -1)
        bone("Shin" + side, "Thigh" + side, sign * 15, -113, -3)
        bone("Foot" + side, "Shin" + side, sign * 22, -151, -4)
    weights = np.zeros((len(p), len(bones)))
    names = list(bones)
    weights[:, 0] = 1

    def layer(bone, t):
        weights[:] *= 1 - t[:, None]
        weights[:, names.index(bone)] = t

    layer("Spine", ramp((y + 69) / 16))
    layer("Chest", ramp((y + 51) / 14))
    layer("Neck", ramp((y + 24) / 8))
    layer("Head", ramp((y + 17 + 0.67 * np.clip(z, 0, 6)) / 8))
    for side, sign in [("R", -1), ("L", 1)]:
        same = x * sign > 0
        arm = same & (y > -69)
        # Axilla and shoulder roll transition across the deltoid.
        shoulder = ramp((a - 10) / 15) * ramp((-y - 17) / 9) * ramp((y + 47) / 12)
        shoulder = np.maximum(shoulder, ramp((a - 18) / 4) * ramp((-y - 29) / 8))
        layer("UpperArm" + side, arm * shoulder)
        # Project along the limb. Using lateral distance alone incorrectly weights fingers.
        elbow = 0.62 * (a - 31) - 0.52 * (y + 44) + 0.58 * (z + 1)
        fore = arm * ramp((a - 18) / 7)
        layer("Forearm" + side, fore * ramp((elbow + 13) / 26))
        wrist = 0.41 * (a - 42) - 0.37 * (y + 55) + 0.82 * (z - 16)
        layer("Hand" + side, fore * ramp((wrist + 5.5) / 11))
        leg = same & (y < -67)
        # Distance from the bottom of the pelvis attenuates influence near the midline.
        thigh = ramp((-y - 65) / 23) * np.clip(
            np.hypot(a, np.maximum(0, -y - 82)) / 13, 0, 1
        )
        layer("Thigh" + side, leg * thigh)
        layer("Shin" + side, leg * ramp((-y - 102) / 22))
        layer("Foot" + side, leg * ramp((-y - 145) / 10))
    # Relax over connectivity only, avoiding bleed between fingers and across the groin.
    for _ in range(6):
        weights[:cut] = 0.68 * weights[:cut] + 0.32 * (average @ weights[:cut])
    if refine:
        from pathlib import Path

        with np.load(
            Path(__file__).resolve().parents[1] / "assets/bind.npz"
        ) as changes:
            weights[changes["row"], changes["col"]] = changes["values"]
    ids = np.argsort(-weights, axis=1, kind="stable")[:, :4].copy()
    w = np.take_along_axis(weights, ids, axis=1)
    w[w < 1e-6] = 0
    w /= w.sum(axis=1, keepdims=True)
    ids[w == 0] = 0
    return bones, (ids, w)
