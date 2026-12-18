# Inspecting an exported character

From the repo root run these checks with the project Python environment and installed npm packages. The render test uses local Microsoft Edge through Playwright. Use a clothed MetaArcane export with the skinned Face mesh.

```
python -m unittest rig_checks.test_weights
node rig_checks/stress.cjs local/Fixed.glb
```

The first test checks the live cage at three body sizes. Morphs must preserve vertex influences while moving bind pivots. Fingers, toes and elbows have separate minimum influence checks to catch stray torso weights.

The second test opens the exported GLB with Three.js locally. It samples ten poses at five fractions each, including bind. The angles are manually chosen stress cases informed by the supplied posture studies. They do not represent tracked motion. See studies.json for the exact joint angles relative to bind. These poses are also used to fit the weights. Always run a separate test with `node rig_checks/stress.cjs local/Fixed.glb --holdout`. It reads holdout.json and writes local/holdout/ without overwriting the fitted cases.

Inspect local/rig_checks/poses.png for pinching, collisions, gaps, texture distortion, silhouette and lost volume. The sheet shows full excursions. poses.json records every step. Edge lengths use the exported skin with linear blend skinning. Each row covers all edges touched by moving bones or descendants, including connected stationary endpoints. UV seam splits can duplicate an edge. Edges shorter than 1 mm at bind are excluded. The worst and compressed pairs identify maximum extension and compression in GLB vertex indices.

Exit 1 means a check failed. Edges shorter than 50% or longer than 200% of bind length are flagged at any sample. The threshold is a diagnostic chosen for this project. A flagged compression can be a legitimate fold. A clean run cannot rule out collisions, shading errors or volume loss. Use visual review before accepting the rig.

