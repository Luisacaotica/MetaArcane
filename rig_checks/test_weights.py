"""Run from the project root with python -m unittest rig_checks.test_weights."""

import unittest

import numpy as np

from cage import REST, deform, rig


class BindingChecks(unittest.TestCase):
    def test_identity_extremes(self):
        variants = [
            {k: v for k in ("Height", "Shoulders", "Hips", "Waist", "Stylize")}
            for v in (0, 50, 100)
        ]
        x, y, z = REST.T
        levels = []
        for cfg in variants:
            with self.subTest(cfg=cfg):
                p, height = deform(cfg)
                bones, (ids, w) = rig(p, height)
                names = list(bones)
                self.assertEqual(ids.shape, (len(REST), 4))
                self.assertTrue(np.all((ids >= 0) & (ids < len(names))))
                self.assertTrue(np.all((w >= 0) & (w <= 1)))
                np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
                self.assertTrue(
                    np.isfinite([pivot for parent, pivot in bones.values()]).all()
                )
                levels.append((bones["Head"][1][1], bones["HandL"][1][0]))
                if cfg["Height"] == 0:
                    fixed_ids, fixed_w = ids, w
                np.testing.assert_array_equal(ids, fixed_ids)
                np.testing.assert_array_equal(w, fixed_w)
                for side, sign in (("L", 1), ("R", -1)):
                    for bone, mask in (
                        ("Hand", (x * sign > 32) & (z > 22)),
                        ("Foot", (x * sign > 0) & (y < -155)),
                    ):
                        influence = (w * (ids == names.index(bone + side))).sum(1)
                        self.assertGreater(influence[mask].min(), 0.95)
                    limb = (x * sign > 26) & (y > -67)
                    chain = [
                        names.index(name + side)
                        for name in ("UpperArm", "Forearm", "Hand")
                    ]
                    self.assertGreater(
                        (w * np.isin(ids, chain)).sum(1)[limb].min(), 0.99
                    )
        self.assertTrue(
            (np.diff(levels, axis=0) > 0).all(), "Head and wrist must follow morphs"
        )
