# Fixed-topology roadmap

Each phase gets its own branch, commands, outputs and inspected renders. Keep evidence with private inputs in local/. Stop after two failures with the same approach and propose a different one. Keep the repository private. Historical checks below are for the legacy generator only.

- [x] 0 · Audit existing code, compare pinned candidates and document the neck transition, license inventory and visual direction. Re-run prototype checks and inspect renders. See DECISIONS.md, LICENSES.md and STYLE.md.
- [x] Begin the ICT / HM08 fixed cage preview on phase-1/fixed-cage.
- [x] Join 80 and 48 edge rings, check closed directed edge incidence and inspect matching clay and painted views. Verify 52 channels, fixed UVs across two presets, normalized weights and a validated GLB.
- [x] Replace individual hair geometry in the default style with large beveled panels and masked PNG brush cards.
- [x] Replace the collapsed projections with a seam-split atlas, add quad and checker inspection and export welded OBJ geometry with UVs. Shorten the neck by 2.1 cm.
- [x] Add PMX and binary XPS inspection, independent GLB audits, motion stress cases, a separate holdout set and close-up sheets.
- [ ] Resolve seven holdout pose failures. Investigate shoulder pivot placement, clavicle support, hip folds and pose-driven correctives. Keep the holdout independent of fitting. Review the checker transition under the jaw, posterior teeth, fringe gaps and 43 high-valence poles. Compare a lighter cheek and forehead layout against the supplied wire reference.
- [ ] Inspect the remaining interior boundaries and the tongue, eyelid closure, ear detail and brow silhouette. Check full range of motion under multiple lights and verify the neck at every extreme. Keep Phase 1 open until these checks pass.
- [ ] 1 · Author a single adult quad master with welded neck, closed mouth bag, eyes and oral components. Remove unwanted anatomy. Freeze vertex order, UVs, rest pose and weight maps. Require zero non-finite values, degenerate faces, flipped normals and unexplained boundaries. Verify normalized weights, seam continuity and range of motion.
- [ ] 2 · Implement identity, style and body offsets. Hash topology and UVs across every morph. Run 1,000 seeded slider combinations with lip, eyelid, teeth and tongue intersection checks. Measure slider updates under 100 ms.
- [ ] 3 · Map all 52 ARKit names, visemes and joy, anger, sorrow, shock, wink, disgust, fear, contempt and smirk. Check region masks, duplicate motion, lip seals, mouth interior and eyelid closure at every eye size. Inspect front, three-quarter and side sheets for every expression.
- [ ] 4 · Add corrective offsets for shoulders, elbows, hips, knees and jaw. Drive wrinkle maps from motion. Replay the full range with mixed expressions and reject seam or joint failures.
- [ ] 5 · Bake painterly materials to portable textures. Show three looks on one head and wait for the user's choice. Verify lighting reversal and viewport-to-export image differences.
- [ ] 6 · Layer hair cards, lashes and feathered brows. Check eyeball and lid clearance, hair silhouette and plain black underwear coverage through the full slider and pose sweep.
- [ ] 7 · Test the Tasks landmark model on paintings. Allow manual correction. Fit camera, silhouette, identity and color. For every private test image render an aligned comparison and overlay. Require held-out mean landmark error divided by interocular distance below 5% on photos and 8% on art. Report eye spacing, nose length, lip and jaw width separately.
- [ ] 8 · Implement explicit webcam activation and video input, smoothing, recording and export. Verify frame timing, handedness and round-trip playback.
- [ ] 9 · Produce animation and game GLB and FBX presets. Check LOD0–3 counts, silhouette, UVs, morphs and four-influence limit. Require zero GLB validator errors. Reimport both formats in Blender and compare skeleton, names, textures and animation.
- [ ] 10 · Playwright coverage for every control, deterministic seed, identical project round trips, undo, redo and randomization. Report fit time, export time, FPS, slider latency and peak VRAM under 7 GB on target hardware. Repeat performance measurements after each major change.

## Legacy evidence and detailed regression cases

The following results describe the previous procedural prototype, including the former counts before the visual checkpoint. Use the Phase 0 measurements in DECISIONS.md for the current baseline.


# MetaArcane test plan and production backlog

Checked items describe results obtained on the development machine. Open items are future work. Run the commands in README.md to regenerate local evidence.

## P0 · Reproducibility and privacy
- [x] Build from a dedicated Python 3.10 environment with npm dependencies.
- [x] Confirm GitHub visibility is PRIVATE before pushing. Ignore both image folders, local outputs, GLBs and dependency directories.
- [x] Start the loopback server and load the editor in Edge at 1280 × 840.
- [ ] Test Launch.cmd on a clean Windows account with spaces and non-ASCII characters in its home path.
- [ ] Simulate interrupted installs, a busy port and a missing model dependency. Provide actionable recovery messages.
- [ ] Block external requests during an offline session and verify import, sculpting and export.
- [ ] Verify keyboard navigation, 125% and 150% scaling, 1366 × 768, 1440p and ultrawide layouts.

## P0 · Character geometry and coverage
- [x] Test minimum and maximum control combinations across four hair choices for finite geometry at LOD 2.
- [x] Inspect the initial full body and portrait. Correct front hair obstruction and open shoulder tips.
- [x] Check all indices, joint ranges and weight sums on the three default meshes.
- [ ] Replace overlapping torso and limb patches with welded edge loops. Count boundary, non-manifold and zero-area triangles.
- [ ] Add knuckles, nail beds, articulated thumbs, separate finger bones, ankle contours and toes.
- [ ] Refine the collarbones, deltoids, elbow folds, knee and ankle transitions.
- [ ] Fit top and shorts to the same deformation cage as the body. Remove covered geometry and add automated coverage checks.
- [ ] Render 24 azimuths × 5 elevations for each of 200 seeded body shapes. Reject clothing holes, exposed interior shells and floating strands.
- [ ] Verify real-world height and floor contact at all height settings with and without hair.

## P0 · Face tracking and likeness
- [x] Detect landmarks on both local test portraits and generate baseline and Stylize 76 meshes for each.
- [x] Measure frontal eye spacing, mouth span and both eye widths directly on generated geometry, normalized by eye-to-chin distance.
- [x] Confirm baseline spacing and mouth span agree within rounding on the two fitting inputs. Individual eye widths differ by up to 2.4%. Stylize 76 increases widths by roughly 37–44% relative to the source. These measurements reuse fitting landmarks and cannot establish identity accuracy.
- [ ] Reserve independent validation landmarks for cheek outline, brow arc, canthi, jaw angle, nose tip and lip contour.
- [ ] Test no face, multiple faces, profile, glasses, bangs, closed eyes, harsh shadows, roll, EXIF orientation and corrupted JPEGs.
- [ ] Add portrait alignment and a projection overlay with per-landmark errors. Store regression fixtures only with permission.
- [ ] Support separate front and side views, including calibrated camera distance and perspective.
- [ ] Have an artist annotate target silhouettes and feature ratios across the supplied style boards. Compare matched head angles and lighting.
- [ ] Expand stylization to cheek planes, orbital depth, nose bridge, jaw taper, temples and asymmetry.

## P0 · Deformation and motion
- [x] Assert 52 unique channel names and nonzero finite displacement for every channel at all three LODs.
- [x] Exercise 20 library poses, inspect shock, preview the sample CSV, and run the head and arm test.
- [x] Reject missing channels, repeated timestamps and NaN. Compare every sample CSV coefficient to the exported animation accessor.
- [ ] Add eyeballs and lids with corneal clearance, independent gaze rotation, tear line and a continuous blink seal.
- [ ] Add oral cavity, teeth, gums and tongue rig. Check jawOpen plus mouthClose, funnel, pucker, smiles and speech.
- [ ] Add pose-space corrective shapes for elbow, shoulder, hip, knee and neck flexion.
- [ ] Test left/right semantics against a known asymmetric capture. Add a real-time tracker with explicit camera consent and recording controls.
- [ ] Support capture timecodes, calibration, smoothing, dropped frames, mirrored sources and 24/30/60 fps resampling.
- [ ] Check expressions at 0%, 25%, 50%, 75% and 100%, all pairwise extremes and ten minutes of real speech.
- [ ] Benchmark foot sliding, wrist collapse and shoulder volume loss on walk, squat, reach, jump and seated clips.

## P1 · Painterly surfaces
- [x] Generate deterministic skin variation, blush, freckles, cheek planes, eye paint, hair streaks and forehead creases.
- [ ] Unwrap shared UVs and test checker distortion. Bake base color, roughness, normal and cavity maps at 1K, 2K and 4K.
- [ ] Add brush direction fields aligned with anatomy and independent shadow, highlight and gradient layers.
- [ ] Drive wrinkle normals with brow, cheek and lip compression. Check for flicker with moving lights.
- [ ] Review dark, medium and light palettes under neutral, warm, rim and engine lighting. Verify linear to sRGB handling.

## P1 · Interchange and performance
- [x] Validate the three animated defaults and browser-downloaded clip with gltf-validator. All four returned zero errors and warnings.
- [x] Confirm descending default triangle counts of 141,824 / 63,958 / 27,628. Hair choice changes these totals.
- [x] Exercise randomize, undo, JSON save and reload, and switching LOD.
- [ ] Import into Blender, Godot, Unity and Unreal. Check rest transform, scale, material colors, hierarchy, morph names, time range and animation playback.
- [ ] Verify mesh swaps preserve animation and silhouette. Add independent morph budgets, sparse accessors and a low-cost crowd LOD.
- [ ] Measure CPU, RAM, GPU and VRAM on the RTX 4060 Ti 8 GB and Ryzen 5 5600X. Record p50/p95 rebuild time, frame time and peak allocation.
- [ ] Soak-test 1,000 slider edits, 100 project reloads and repeated imports. Track memory after disposal.
- [ ] Test exported assets with engine compression enabled and disabled. Compare render captures at identical distances.
- [ ] Add automated release artifacts, versioned project migrations, dependency locks and a clean-machine installer.
