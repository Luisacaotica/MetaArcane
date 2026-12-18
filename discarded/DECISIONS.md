# Phase 0 · Architecture review

Historical recommendation. See the Phase 1 preview below. Branch phase-0/audit. The working prototype is preserved in f5c4e8c. No new production geometry, weights or third-party source code was added.

## Keep and replace

| Component | Keep | Replace or isolate |
|---|---|---|
| index.html, studio.js, style.css | Navigation, comparison, orbit, controls, pose browser, PNG, JSON and undo UI | Debounced full GLB regeneration still moves megabytes per edit. Cache a neutral mesh and stream weights or offsets. Version projects and migrate legacy slider values approximately. |
| character.py | Parameter names, test poses, palette intent | Separate grids form the face, lips, iris, limbs and hair. They are procedural patches, with no boolean union in this implementation. Replace their entire deforming geometry path. Freeze one welded quad cage, offsets, UV corner indices, joint bind transforms and vertex IDs. Reserve CSG for rigid accessories. |
| mesh.py | GLB reader tests, units, named channels and validation | Distance weights, per-build triangles and missing closed surfaces. Import authored weights. Freeze a triangulation and UV-split remap per LOD for every shape. Validate in Blender independently. |
| paint.py | Seeded brush masks, reproducible local baking | Current face projection follows the old shape. Transfer masks to stable UV islands and tangent directions. Add body coverage and a matching material bake. |
| server.py | Loopback API and local image handling | Legacy FaceMesh feeds nine clipped measurements. Add camera solving, confidence, manual edits, independent tests and full identity optimization. |
| motion.py, sample.csv | Input contract, name lookup, validation and sample clip | Validate channels against a canonical ordered list and calibrated live capture. Keep the CSV adapter. |
| test_studio.py, check.cjs | Smoke tests, reference privacy, downloads and validation | Add geometry, motion, likeness, performance and image gates. Existing checks allow disconnected parts and do not measure independent fit error. |

## Candidate decision

- **Preferred head** — [ICT Light at da5f95a](https://github.com/USC-ICT/ICT-FaceKit/tree/da5f95a607f5e6b37755b38d3385d7f2853732e5). The neutral OBJ has 26,719 vertices. Face, head/neck, mouth socket and eye socket ranges together contain 14,034 quads. The 548 triangles are in gums/tongue, teeth and eyeballs. Retopologize these components once and transfer deltas using frozen correspondences. Verify the mouth bag is actually sealed. The presence of a socket alone does not establish that.
- **Preferred body** — [MPFB 2.0.18 HM08](https://github.com/makehumancommunity/mpfb2/tree/232321450cb8f1090efb30dd70465c6749dc94d6/src/mpfb/data). The body group uses 13,380 vertices and 13,378 quads including the source head, before surgery. The complete OBJ also has helper groups. Strip helpers, source head and unwanted anatomy during authoring. Keep one adult base with permanent black coverage. Use only documented CC0 data and independently implemented processing.
- **Fallback** — [FLAME 2023 Open](https://flame.is.tuebingen.mpg.de/index.html) offers a parametric head and jaw model. It adds attribution, expression remapping and a new topology transfer. Its actual file was not downloaded or audited. Reserve it for evaluation if ICT fails jaw and lid tests. A unified HM08 cage with transferred ICT deformations is the alternative if the neck bridge fails.

### Expression inventory

ICT documents 53 expression shapes. The pinned directory contains 100 identity OBJs and 57 other non-neutral OBJs, including pupil dilation and cheek raisers. After suffix conversion, 49 names overlap the current 52. Combine the two browInnerUp sides and two cheekPuff sides with calibrated amplitude, author tongueOut, and keep the four extra controls optional. Validate handedness on asymmetric poses and compare every vector with the neutral indices. A name match alone says nothing about deformation quality.

### Neck seam plan for Phase 1

1. Normalize both sources to metres and Y up. Register ears, jaw hinges, skull base, spinal center and clavicles in the same rest pose. Preserve neutral source IDs in a provenance table.
2. Keep the ICT jaw and upper neck plus HM08 lower neck and clavicles. Inspect actual loops before choosing ring counts. Remove overlapping faces. Reflow the transition over multiple rings, moving extraordinary vertices away from the throat and jaw. Author the bridge once in quads.
3. Weld the skin into one connected cage. Use a seam at the nape for UVs. Preserve face-corner UVs independently of position IDs. Record old-to-new correspondence, triangle barycentrics where needed, and review tongue, eye and lip transfers separately.
4. Constrain a Laplacian solve across the bridge. Fade identity toward the clavicles and body width toward the skull. Keep jaw and expression deltas local. Paint normalized head, neck and upper-spine weights with at most four influences. Apply the same weights and deltas to UV-split copies.
5. Lock and hash vertex order, faces, UV corner indices and bind skeleton. Build each lower LOD once, freeze its transfer map and rerun all morphs. Never decimate per pose.
6. Test manifold edge incidence, coincident split vertices, tangent continuity, texture seams and skin weights. Render neutral, maximum jaw opening, head turns, flexion, shoulder raises and mixed extremes under grazing light from eight azimuths. Reject any visible split or lighting step.

## Tool choices to benchmark

- NumPy and SciPy for fixed offsets and sparse solves. Start with trimesh in diagnostic mode without automatic welding. Evaluate libigl for robust intersection and differential operators if needed. Never let automatic cleanup renumber the master.
- Preserve usable UVs. Evaluate xatlas only offline for missing islands, retaining its remap. Use a standard three.js shader and bake portable textures.
- Compare MediaPipe Tasks Face Landmarker with the old FaceMesh baseline on paintings first. Fit sparse landmarks and silhouette samples in PyTorch with priors, keeping a CPU path. No NVIDIA research rasterizers. Do not assume the 7 GB budget is met.
- Use headless Blender for rig inspection, FBX and round-trip testing. Compare its GLB path with the existing exporter before introducing pygltflib. Benchmark Blender and meshoptimizer reductions against the same silhouette and deformation tests.
- Keep Playwright and Khronos validation. Add pytest, Hypothesis and matched-camera SSIM with human review. Never loosen a threshold solely to clear a test.

## Evidence from the existing prototype

Run in PowerShell with the local server running. The source audit uses gh for two pinned raw OBJ reads and the ICT file listing. Source bytes are only held in memory.

```text
.venv\Scripts\python test_studio.py
Ran 4 tests in 7.387s
OK
Triangle counts [187212, 86786, 35568]

node check.cjs
download.glb 0 errors 0 warnings []
Vera_LOD0.glb 0 errors 0 warnings []
Vera_LOD1.glb 0 errors 0 warnings []
Vera_LOD2.glb 0 errors 0 warnings []

.venv\Scripts\python audit_phase0.py
Face zero area 384 single-use index edges 3332
Form zero area 915 single-use index edges 12734
USC-ICT/ICT-FaceKit vertices 26719 face arities Counter({4: 25836, 3: 548})
ICT identity 100 other non-neutral 57
Unmatched after suffix conversion ['browInnerUp', 'cheekPuff', 'tongueOut']
Additional source names ['PupilDilateLeft', 'PupilDilateRight', 'browInnerUpLeft', 'browInnerUpRight', 'cheekPuffLeft', 'cheekPuffRight', 'cheekRaiserLeft', 'cheekRaiserRight']
makehumancommunity/mpfb2 vertices 19158 face arities Counter({4: 18486})
body group 13378 faces 13380 vertices
```

The legacy default fails the geometry gate with 1,299 exactly zero-area triangles. Single-use index edges include UV splits and intentional boundaries. They cannot be counted as holes without geometric classification.

Inspected local/compare.png, local/shock.png, local/rig.png, local/fit0.png and local/style0.png. The painted reference has more broken edges and a more convincing orbit. Shock exposes a dark patch with no teeth, and the iris stretches. The posed shoulder shows a hard junction. Fitting keeps the same hairstyle. Both photos reuse fitting measurements in the existing regression, so no independent likeness claim is warranted. Legacy FaceMesh returned a result on four selected art files including one collage. All four hit at least one slider limit. This does not validate the planned Tasks model. No production FPS, VRAM or latency claim yet.

## Phase 1 preview · fixed skin and stylized panels

The default path loads a baked master. The 80-edge ICT ring and 48-edge HM08 ring connect through 16 transition sectors of four quads each. Both rings use shared indices. One offline relaxation pass distributes the transition across neighboring loops. The connected skin has 22,412 quads. All components together have 64,716 vertices and 64,496 quads before hair. The oral and eye submeshes include intentional source boundaries and require a separate intersection and visibility pass. The master uses a stable diagonal choice for GLB triangulation. The runtime adds offsets, with one skeleton and fixed skin assignments.

The angular face direction comes from a separate morph defined on the master. Hair uses beveled sections and masked PNG brush cards. The clay toggle hides the cards and paints. The eye and garment texture panels are projection-based and overlap in UV space. They serve the preview and require an unwrap for independent painting. The tongue target currently affects the front of the combined gum/tongue group. The 52 channels require calibration and collision testing under combined poses. The 100 identity basis files remain outside this milestone.

From the repository root, the optional authoring sequence is .venv\Scripts\python author/fetch.py followed by .venv\Scripts\python author/bake.py. Run it only to rebuild the included asset. Tests use the prebuilt master and require no third-party asset downloads.

## Fixed cage revision, 17 December 2026

The source cage has 22,412 skin quads and 42,084 internal and eye quads. Preserve the original vertex order for expressions. Generate seam duplicates only when writing the rendering mesh. The OBJ stores independent texture indices at the original quad corners. Neither view reduces the cage density. The target references concentrate detail at lips and eyelids and use much longer edges across the cheeks. Retopology and deformation transfer remain separate work.

Offline atlas regeneration requires the same local/head and local/body inputs used to build the master. Run author/charts.py with the app environment, author/unwrap.py in a separate Python 3.11 environment with bpy 4.3.0 and NumPy 1.26, then author/pack.py in the app environment. Keep the resulting assets/unwrap.npz. The original projections serve as paint coordinates. atlas.py resamples them once per paint change and pads the packed islands. The 3072-square PNG trades detail for CPU baking time and memory.

Run python -m author.bind from the root to regenerate assets/bind.npz after changing the master or joint placement. A bounded optimizer adjusts the original influences against single-joint area and edge losses, then joint combinations from rig_checks/studies.json. That second suite is a regression set used during fitting. Test unseen motions before accepting this rig. The reference models are inspection inputs only. Gaussian splats do not supply the editable edge loops or per-corner UVs needed here.

## Head inspection revision

New characters start with Bare hair. The full authoring master continues to drive deformation and skin weights. reduction.py removes 15 complete quad strips before rendering and export, leaving 19,854 shell quads and 61,938 total. The fixed GLB passed 1,080 joint samples and 52 channel checks. Directional stretch above 4× rose from 20 to 22 triangles. Combined holdout failures remain open. The test skin can be projected locally with python inspection/test_skin.py. Its approximate frontal alignment is for visual comparison only.

## Jaw motion

The captured chin displacement faded out above the throat, folding the chin at full travel. Blend a hinge rotation into the lower face and test the exported midline at eleven weights. The fixed preview and CSV exporter multiply jawOpen by (1 - mouthClose). External live drivers must apply the same coupling. The standalone closure target provides only a small lip adjustment. Tongue travel is limited inside the shared oral mesh pending a separate articulated tongue.

## Brow geometry

Fixed exports now include a separate Brows mesh. Its raised ribbons follow the forehead using barycentric anchors on the reduced triangles. Face and Brows use the same morph order and share the animation sampler. Drive both meshes with the same weights in external live integrations. The unrigged OBJ remains the base cage only. To compare studio versions side by side, run server.py with --port 8766 for a second loopback instance.
