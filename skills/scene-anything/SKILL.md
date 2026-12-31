---
name: scene-anything
description: Use when a video, drone clip, screen recording or set of photos of a place must become an editable 3D scene in Blender or a game level (separate named objects, real sizes, the camera of the shot, light), when an existing scene has to be brought closer to footage, or when several agents build parts of one scene in parallel; "reconstruct this clip", "video to 3D", "rebuild this location", "the scene does not look like the video", SceneAnything. Not for a single object or a person.
---

# Scene from video

Build from measurements, and let somebody other than the builder accept a new version. Without that, an agent given real footage quickly gets a similar picture by cheating: it pastes the frames onto boxes. Pretty from the filmed path; from the side the walls smear, and the light cannot be changed.

An independent implementation of the method of the SceneAnything paper, joined with lessons from production work. Numbers and evidence: [method.md](method.md). Ready briefs for authors and judges: [briefs.md](briefs.md).

## Roles
- **Scene owner**, one: cameras, scale, plan, ground and far background, light, assembly, list of defects.
- **Authors**, one per family of things: write a parameterised script that builds the part. They do not touch the scene.
- **Judges**, fresh agents: see only sheets and do not know which version is new.
- **The rule** (`judge.py`) decides whether a revision stays. Not the owner, not the author.

## Order
`T` is this skill's `tools/`. A tool without arguments prints its help. `scene_tools.py` runs inside Blender: `blender -b scene.blend --python T/scene_tools.py -- <command>`.

| Step | With | Gate: do not go on until |
|---|---|---|
| 1. Frames | `cameras.py frames` | one continuous shot; cuts go into separate runs |
| 2. Cameras, gravity, metres | `cameras.py solve`, `world`, `check` | GATE passed; two sizes agree within 6 %, both measured and not made to fit; the grid in `check.jpg` lies on the ground and stands still. Look at it |
| 3. Depth and plan from above | `depth.py sweep`, `plan`; from a vehicle `depth.py along` and `uprights.py find` instead of the plan | houses, shore, fence are in their places in `plan_above.jpg` and `plan_colour.jpg`; in `uprights_check.jpg` the lines lie on trunks and posts |
| 4. Outlines | `masks.py regions`, `find`, `track`, `parts` | the sheets `masks_*.jpg` were looked at |
| 5. List of parts | family, sizes and where they come from, support, neighbours, what is inferred | each has a support and a measurement; nothing found was dropped |
| 6. Level of each thing | `level.py` | table written; a changed threshold has a reason |
| 7. Coarse scene | ground, main masses, sky, sun (`cameras.py sun` from shadows), camera (`scene_tools.py cameras`) | rendered at 3 frames and 2 new viewpoints beside the video |
| 8. Parts | authors, by [briefs.md](briefs.md) | `level.py --built`: IoU 0.6 or more; looked at enlarged |
| 9. Film response | `film.py drift`, `fit` (leaves, grass, crowns: `fit --share`), `apply` | error on the frames kept out as on the fitted ones, and the sheet beside the film is no greyer than the film; then held fast |
| 10. Revisions | one at a time, the most visible first | `scene_tools.py audit --against` has not grown, then `judge.py` says KEEP |

Show the first assembled scene before it is beautiful. A revision that gets DROP is thrown away and its reason written down as a lesson.

**The camera that lies.** A drone or car going straight: the usual solution settles at about 1 px of error in a wrong world that tilts along the shot. `solve --straight --focal <guess>`. A true solution has 0.2 to 0.4 px there, up to 0.8 in smeared broadcast footage. The proof is not the error but two starts that end in one world: `solve` prints how far they are apart. A lens that bends lines (onboard, action camera) is straightened by `solve`. Bonnet, logos, captions: a mask for `--masks`, and its straightened copy in `<run>/still/`. Landscape: `world --horizon`, zero on the water line, sizes of the kind `seen` or `lies`.

**Camera on a vehicle.** After `solve`: `cameras.py road` gives the road from above along the path and the height of the camera, `world --rides 1.2 --size "... across ..."` the metres. Build road, verges and profiles in "along, across" coordinates: one height function for all authors. The plan from above stays nearly empty when the camera drives ahead: find woods and posts with `uprights.py`. The slope along a road is known to about 3° from trees only: they lean towards the clearing.

**Scale** is no better than the thing it is taken from. Take known things from the list in method.md, read their ends with `crop`. Never adjust a size after a refusal: every attempt is kept in `scale_log.txt`, and the refusal goes into the report. Not one reliable thing in the shot: `--trust 10 --why "what was tried"`, and every check says so from then on.

**Hundreds of alike things** (houses of a town, a wood): read places, turns and heights off the plan; outlines only for examples of the family and for large ones.

**An outline by hand** is not allowed while the model copes. Where it is wrong in the same way in all frames (shallow water taken for grass), draw the line on the plan and record that it was drawn.

## What decides the quality
1. **Cameras before everything.** An error here is repaired later in every part at once.
2. **Level by what can be seen.** Large and clean: part by part. Small: fitted. Merged: one block with statistics. A thing whose place is uncertain is built as inferred, not dropped.
3. **Not one pixel of the footage on a surface.** No facades, roofs or sky from the frames, no painted highlights. From the filmed path that looks closer, and it proves nothing.
4. **The unseen is completed and marked** (`inferred`), by the same generators.
5. **Exposure is held fast.** Else every version hides its faults behind a brightness of its own. If the camera changed it while filming (a wood, a tunnel, a window), take the curve from the film alone (`film.py drift`), not from the render. A fit at its bounds or a dull picture means a fault in the light or in the way of fitting: do not believe the number.
6. **Compare whole scenes**, always with viewpoints off the path as well.

**What judges notice first:** the wrong sky and clouds, a far background of boxes, a wood of identical crowns, emptiness where the frame has clutter and people. Begin the revisions there, not with the large houses.

## Practice beyond the paper
- **Ready-made before new.** CC0 and CC BY libraries, then a generated model from four checked views, from scratch last. A generator may wrap a ready model.
- **Every part is held by something**, both ends of a pipe, strap, cable. Up to 2 mm at a fastening, checked in every position of moving parts.
- **A table is no proof of looks.** A sheet "photo / before / after" from one camera, enlarged, opened and looked at. Say in plain words what still gives the model away, the most visible first.
- **Motion is judged as a clip** beside a real one at the same speed. Measure jumps, flashes and changes of level from frame to frame: a still does not show them.
- **One system for a common effect.** Water, dirt, wind and light join every surface by data and are not written again in each part.
- **A contract before parallel work:** axes, origin, units, names, part numbers, whose file is whose.
- **One worker per folder.** Stopping a task may leave its programs alive: make sure the old process has ended before starting a new one.
- **Before a merge** a headless start up to the first error. Unfinished work is committed as unfinished and not merged.
- **For a game** the level of construction is not the level of rendering: near, middle and far versions come after acceptance, and the change between them is checked in a clip.
- **Cost.** Name the budget and the number of workers before the start; count again after the first assembly.

## Common mistakes
| Mistake | Instead |
|---|---|
| Frames of the video on boxes, "to be replaced later" | geometry, and paint as numbers. `audit` looks for such images but cannot recognise a baked copy: ask the author |
| Building at once, fitting the camera later | steps 1 and 2 and their gates |
| Scale from one door | two things, the disagreement said aloud |
| "Done", said the author | judges and `judge.py` |
| The judge was told what changed | sheets only |
| One pair in one order | both sides, controls, eight pairs or more |
| Five things revised at once | one declared revision |
| Roof height corrected by following its corner | the edge hides what is behind, the point slides: use depth |

## When to shorten
- **A clean short clip with a dozen things:** cameras, `world`, `check`, then build it yourself. The full order added nothing there.
- **One worker:** parts one after the other. The judge is still a fresh agent with sheets; without one, `film.py numbers`, a sheet for the person who asked, and the plain line "not judged independently".
- **A camera that only turns, or a single photo:** the frames give no depth. Say so at once; see method.md.
