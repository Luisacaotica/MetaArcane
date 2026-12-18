# Independent GLB review

Run from the repository root against an exported fixed-cage GLB with Python, NumPy, Pillow, SciPy, Three.js, Playwright, and Edge. Use a unique output directory for each revision. Run all three commands even after failures. The renderer intercepts requests locally. It does not use the studio server or the generator's arrays.

```powershell
.venv\Scripts\python qa/audit.py local/Fixed.glb --out local/qa/current --steps 6
node qa/closeups.cjs local/Fixed.glb local/qa/current
.venv\Scripts\python qa/sheet.py local/qa/current
```

A failed audit returns 1 and writes audit.json with a SHA-256 digest, regional counts, all pose samples and channel results. For a longer sweep set --steps 72 for 1,080 poses. Compare runs with the same step count. The subject is the single Face primitive containing the combined body and oral/eye components. Packed float attributes and translation-only rest transforms are assumed. Rendered body tests hide separate hair meshes. Bone-defined regions are approximate and can overlap at joints.

## Independent rejection criteria

- Reject any zero-area 3D triangle, unusable UV direction, UV outside the unit tile, or adjacent noncollapsed UV faces folded over a shared index edge. Surface stretch uses the ratio of singular values in texture pixels per metre. Reject regions with over 5% of faces exceeding 4× anisotropy. P95 excludes collapsed faces. The test does not rule out overlaps across distant islands.
- Reject non-normalized skin weights and split weights or morphs on exactly coincident positions. Coincident but intentionally independent surfaces may need manual classification.
- For each individual joint rotation, transform all descendants about the joint pivot. Reject moving transition triangles shrinking below 25% of rest area or exceeding 300%. Joint names, angles and worst samples are recorded. These tests detect extreme distortion. They cannot detect all volume loss, bad pivot placement or collision.
- Reject absent, stationary or collapsing targets. Affected triangles under 5% of rest area are flagged at full weight. Verify flagged faces against their intended deformation before certifying. No automatic threshold relaxation.
- Inspect sheet.png and then all twelve original 512 px renders. Reject a visible blue iris through a closed lid, detached lips, teeth cutting through lips, broken facial planes, checker stripes, neck seams or implausible joint silhouettes. Compare clay, painted and rigged views to the private boards under identical camera conditions. A green numeric test cannot override a failed visual review.
- These thresholds are local diagnostic proposals. Passing does not establish release readiness or engine compatibility.

## Baseline before the UV migration

The local/qa/old.glb snapshot had 83,446 collapsed UV triangles out of 128,992 and 1,522 folded edge pairs. Interior surfaces are included. Arm and leg checker screenshots showed broad stripes. A full left blink exposed a sliver of iris. Ninety pose samples flagged both shoulders, wrists, thighs and knees. Seven facial channels showed local triangle collapses. Re-evaluate every revised export instead of carrying these numbers forward.

## Review after the atlas and binding changes

The default export passed 1,080 single-joint area samples and 52 isolated expression checks. Its 128,992 triangles had zero collapsed UVs and zero shared edges with reversed UV orientation. Twenty triangles still exceeded 4× directional stretch, including one in the neck region. The 95th percentile ratios were 1.13 on the arms and 1.22 on the legs. This does not test all island overlaps.

All ten fitted pose sequences passed edge strain. The independent set failed waving, reaching forward, stepping up, walking, stepping sideways, kneeling and sitting. The worst forward reach exceeded 2.25×. Keep visual approval open. Recheck the dark rear teeth, hair streaks, density change under the jaw and pinching at the shoulder and bent hip. A successful audit of the default GLB gives no assurance about arbitrary identity sliders or combined expressions.


## Eyelid visibility

Run python qa/blinks.py to sample the reduced face and eye geometry orthographically at 0.2 mm spacing. Test each eye at open, half and full blink across Stylize 0 and 95, eye size 0/50/100 and openness 0/50/100. Reject any visible globe sample at full closure or a non-decreasing visible area. This checks frontal visibility in the generator. Inspect angled renders separately for intersections and painted lash distortion.

Run node qa/closeups.cjs local/Fixed.glb local/hero/lashes --eyes to render eyes.png with five stages of left-eye closure in painted and clay modes, front and oblique. Look for detached wing tips, color leaking between the lid and lash, or a visible iris at full closure. The fixed GLB stores both upper lash strips in the Brows mesh. External animation drivers should apply the Face weights to Brows as well.

## Lower face comparison

Run python qa/silhouette.py local/hero/before/hero.png local/hero/after/hero.png on paired outputs from qa/hero.cjs. Each sheet contains its own reference row. The three numbers are mean absolute pixel errors for frontal lower-face width, nose profile and mouth-to-chin profile in 280 px tiles. The profile is registered by median forehead depth. Keep camera, model scale and reference constant. The frontal silhouette includes any neck behind the jaw, and no outline test measures cheek relief or expression quality. Inspect clay and painted views as well.
