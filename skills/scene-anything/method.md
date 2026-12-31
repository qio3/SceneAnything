# The method: numbers and details

After "SceneAnything", Xue, Hadadan, Rousselle, Montazeri, Ramamoorthi, Hašan (NVIDIA): [project page](https://research.nvidia.com/labs/rtr/project/sceneanything/), [arXiv 2611.25340](https://arxiv.org/abs/2611.25340), 19 November 2026, supplement on the project page. Retold in our own words; the paper is the authority. On 31 December 2026 the authors' harness, full agent instructions and libraries were announced but not released. Finished `.blend` scenes are on their page; no licence is stated there for them, so look, but do not take parts.

## What the paper shows
| Comparison | Result |
|---|---|
| An agent with Blender and no harness, 30 scenes (Opus 5.5 / GPT-6 Astra, highest effort) | LPIPS 0.66 / 0.69 against 0.51; DINOv3 0.55 / 0.52 against 0.76. Failures: simplified shape, layout, scale, light |
| "Video to 3D" methods, 10 scenes | on new viewpoints DINOv3 0.53 against 0.38 for the best of them |
| Without the level-of-detail rule | plants LPIPS 0.64–0.70 against 0.55–0.58; town 0.53 against 0.49 |
| A weak model as author, a strong one as owner | a scene comes out every time; the weak model in all roles for 19 hours: 1 scene of 6 |
| Cost | 0.9–5.6 M output tokens a scene, median 2.4 M, rendering not counted |

Limits named by the authors: no people and no deforming motion except water; one continuous shot a run; the unseen is plausible but poorer; cameras, depth and outlines are themselves inexact.

## Three kinds of data
Frames are observed. Outlines, cameras and depth are estimates of a model and may be corrected. Unseen sides and surroundings are inferred and marked. A corrected measurement is published again, and whoever built on it redoes the part before the next comparison.

## Cameras and scale
- The authors start from Lyra 2 (ViPE + Depth Anything 3, 128 frames) as a hint, not the truth. Here COLMAP is used at once.
- Camera travels: structure from motion on frames with moving things masked out, focal length free. Median parallax under 30 px: hold the focal length from camera data or a model, the frames do not determine it.
- Camera only turns: solve rotations alone; depth from a model (MoGe-2, Depth Pro, UniDepth) or from known sizes on measured planes.
- A jump in the path: replace the short stretch by a smooth passage between reliable cameras, and check it by itself: one scene through the old and the new cameras beside the frames.
- Scale: two independent things of known size.

**Known sizes, m** (in brackets how far to trust them): door 2.0–2.1 (3 %), step 0.15–0.18 (10 %), storey of a dwelling 2.8–3.2 (8 %), brick with joint 0.075 (3 %), car 4.2–4.7 (6 %), road lane 3.0–3.75 (12 %), parking space 2.5 × 5.0 (5 %), container 6.06 or 12.19 × 2.44 (1 %), basketball court 28 × 15 (2 %), tennis court 23.77 × 10.97 (1 %), football goal 7.32 × 2.44 (1 %), 200 l drum 0.58 × 0.88 (2 %), euro pallet 1.2 × 0.8 (1 %), adult 1.6–1.85 (7 %). Local standards differ. Boats, trees and poles are no use.

## Outlines
- An agent must not draw outlines by hand: worse and dearer.
- Regions without a count (sky, water, far town, wood): Mask2Former. Things: SAM 3 by words, a box for what it missed. Tracking: SAM 2.1; in a crowded scene of identical chairs it confused identities 4 times against 41 for the tracking mode of SAM 3.1, while on thin posts SAM 3.1 is better.
- For a class with ten or more alike things: track through the frames first, place afterwards.
- Place in the world, three ways: the point cloud with votes of the outlines (group by x and y so that trunk and crown stay together; plants of a bed in 3D with a step of centimetres); a ray through the bottom of the thing to a measured plane; bottom hidden: a ray through the top to a plane at the height of the class. A facade or a floor can be straightened into a flat picture whose pixels are metres, and measured there.

## Levels of detail
Formulas and thresholds are in `tools/level.py`. S1: seen in at least 2 frames, median share of the frame from 0.1 %. S2: from 1 % of the frame in at least 3 frames, parts from 15 px wide (largest inscribed circle, median). F: median IoU of outline and silhouette in the assembled scene from 0.6, hidden parts hidden in both. Thresholds may change for a family, with the reason written down.
- An outline that matches does not mean the inside is right.
- Clean beats large: a small clean dormer is fitted, a long merged row of houses becomes one block with measured height, roofline, colour bands and window rhythm.
- A far district, a wood, a slope is one unit: filled inside its outline with measured density, size, turn to the street and colours; heights from well-seen neighbours.
- After assembly compare the largest size of each thing in the new views with its size in the frames. Where the camera comes closer, the author adds one more layer of small detail, marked inferred.
- Ladder of sizes: settlement → house 6–12 m → piece of facade 1–3 m → window, door 0.3–1 m; flower bed → plant 0.2–0.6 m → leaf → edge and vein.

## Light, paint, film
- Outdoors sun and sky, the sun from shadows, the search begun from date, hour and place. Indoors the visible lamps, windows and doors as sources of sky. Real sources, not glowing walls.
- Response of the camera (`tools/film.py`): I = sRGB(T(2^g·w·L)), T(v) = v^c / (1 + v^c/s), c 0.9–1.1, s from 8. Fitted to the medians of lit and shaded pixels of each class and of the sky, every fourth frame kept out. If the camera changed its own exposure, take the change from neighbouring frames. Then hold it.
- The colour of paint is worked out under the fitted light. If light and shade give different colours, fit the light again. A reflectance outside 0.02–1 is an error.
- A reflection painted into a texture freezes when the camera moves. No program here catches that; the scene owner looks.

## Motion
A rigid body, a mechanism (axes, period, speed) or a water surface. Poses are fitted to outlines through the common cameras, the path to what carries it, time to the stamps of the source frames. Check: IoU of the outlines and shift of the centre in every frame; a revision fails if the median IoU fell by more than 0.005. Splashes, thin railings and rotor blades count as regions, not bodies.

## Accepting a revision
The rule as code: `tools/judge.py`.
1. One declared revision with whatever it pulled along. Both versions as whole scenes, same cameras, frames and number of rays.
2. Scene checks: no kind of finding more frequent than in the accepted version. Else refused before any judge.
3. Before judging, declare the pairs (30–40 a group) and the primary group of views.
4. Every pair in both orders. A win needs the same answer in both. Among the pairs are identical pictures as controls.
5. The primary group is won by a two-sided sign test at 0.05, the controls are ties, no other group is lost.
6. Batches of four pairs, not before eight pairs; stop when the outcome of the full judging is more than 95 % certain.
7. A revision for physical correctness, declared as such beforehand, stays if the accepted scene has won no group.

Why so strict: in the paper, on two identical pictures the judges chose a side 61 times of 66, the right one in 72 % of cases. Plants compared each in a scene of its own were won all 18 times by the one with the richer background; in one common scene the outcome reversed.

## Libraries
- A generator enters the library when its revision was accepted, the part was looked at by itself, and the scene and measurements are recorded.
- A lesson: conditions, what was tried, how it ended, where it does not apply. Written after refusals too. In a new scene every fitting lesson gets a mark: taken, changed, rejected, to be checked.

## Our trials, 31 December 2026
| Clip | Without the skill | With the skill |
|---|---|---|
| Clean render of a yard, truth known | cameras 1 mm, scale 2.7 %, sun 1°, new views agree | not run: nothing to add |
| Drone over a harbour town (one of the paper's clips), 8 s | frames glued onto 242 boxes and the terrain, 22 glowing materials, nothing marked inferred | 290 houses as geometry, 179 objects marked, not one pixel of the clip |

Blind comparison on the second clip, skill : glued video, 8 pairs each: frames of the clip **0 : 8** (lost, p = 0.008), hidden frames of the same path **2 : 6**, off the path **6 : 2** (neither of the last two proven on eight pairs, p = 0.29). One run a side, one judge an order. So: from the filmed path the glued video looks closer; geometry wins from the side, near by and under another sun. On the frames we lost on a sky with other clouds, a far town of boxes, a wood of identical crowns and an empty beach.

**Against the authors**, same town, 7 common frames: colour difference from the video 8.7 for them, 10.9 for us (Lab, lower is closer). Their scene has 7,968 objects, 1,274 building parts, 4,014 separate trees, and 673 M faces counting copies. Ours: 497 objects, 290 houses, 65 thousand plant copies, 4.2 M triangles, one worker, 46 minutes, no revision through judges. The layout is alike; we lose on detail.

Steps 1–3 by a fresh agent with only the skill's text: 15 minutes, reprojection 0.36 px, gate passed, scale from 12 parking spaces and a house (2 % agreement, 7 % trust by its own estimate). Its 16 remarks were fixed; nobody has walked the whole order again since. 

**The whole order, once** (forest road from a rally car, 8.5 s, 153 m, 106 frames; broadcast footage with blur, bonnet and captions). Three authors side by side, 70 minutes. Four declared revisions through blind judges, two judges per group of views, controls always a tie:

| Revision | Film frames | Off the path | |
|---|:---:|:---:|---|
| wood: pale separate trunks, ragged crowns, sky holes | 8 : 0 | 8 : 0 | KEEP |
| verges: tussocks, dark hollows, colour by place | 6 : 0 | 8 : 0 | KEEP |
| tape pink and thin, sky white, light without colour | 5 : 1 | 4 : 0 | DROP |
| the same tape and sky, the light keeps its cool colour | 11 : 0 of 14 | 4 : 0 | KEEP |

What it taught:
- **Eight pairs cannot prove 5 : 1.** Declare 14 or more for small differences; 8 are enough for large ones.
- **One fault sinks a revision with two good changes in it.** The judges' notes named it; the next revision without it won.
- **Averages do not see form.** The zone meter called the new wood worse (off by 1.2, then 3.7), every judge preferred it.
- **Fitting the film by pairs of places gives fog** where things never sit pixel on pixel (leaves, grass): the scatter flattens the curve. `film.py fit --share` compares how much of the picture is how dark. The held-out error by pairs was small and the picture still wrong: look at the sheet.
- **The exposure of a camera in a wood changes by 2 stops** in 8 seconds. Read from the film alone it agreed with the render's own difference (correlation 0.78, slope 0.96).
- **Upright trees are no plumb line.** Within a 55° view they gave a lean along the road that changed by 5.7°, while two independent solutions agreed within 0.13°. Neither the lens nor the row-by-row read-out of the sensor explained it.
- **The first pair decides** when a camera drives ahead: of three neighbouring pairs two led to 2 and 7 solved frames, the third to all 106.
- **Seams between authors:** one dug hollows, another planted on the agreed height: 497 tufts hung in the air until the audit said so.
- `level.py` was not used here: the wood and the grass are families from the start, and the levels were set by distance.

Tools on the yard with known truth: camera path 1 mm after alignment, scale 4 %, vertical 0.5°, sun 0.6°, exposure +0.17 instead of +0.15.

## Substitutes
| Authors | Here |
|---|---|
| Lyra 2, GLOMAP | COLMAP through `pycolmap` (`cameras.py`) |
| SAM 3.1 by words | Grounding DINO + SAM 2.1 (`masks.py`); SAM 3 is in `transformers`, its weights are given on request |
| Mask2Former, SAM 2.1 | the same |
| MoGe-2, Depth Pro | `DepthProForDepthEstimation` in `transformers`, not tried |
| Lyra 2 depth | `depth.py`: plane sweep over the solved cameras |
| harness | `scene_tools.py`, `level.py`, `film.py`, `judge.py`: written from the description, tried on a clip with known truth |
