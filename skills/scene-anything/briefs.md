# Briefs

Send the finished text. Fill what stands in angle brackets; leave nothing empty: what cannot be filled in has not been measured.

## To the author of a part
```
You are the author of one part of the scene: <name>, family <windows | fences | firs ...>.
Your folder <own>, your file <gen_name.py>. Do not change other files, do not write into the common scene.

WHAT IS SEEN. Frames <f_0012, f_0030, f_0066>, outlines <masks/name/>. Level <RECIPE | FITTED | PARTS> from levels.json.
MEASURED (metres; x right, y ahead, z up, zero below the first camera):
  <place, turn, width, depth, height, spacing, count; for each number where it comes from>
INFER: <back wall, rear of the roof, gable>, marked inferred.
SUPPORT: stands on <ground>, holds <shelf, pipe>. NEIGHBOURS: <name, distance>.
LIGHT: <blend with light and camera>, film.json. Do not change light or camera.
TAKE FIRST: <generator from the library | CC0 model | generated model from four views>; from scratch last.

DELIVER. A script with its parameters on top (sizes, place, turn, count) that builds named meshes from nothing.
Every object says: component, thing (as in masks/), support, inferred. Closed meshes, bevels, moving parts separate.
Material as numbers: colour, roughness, scale of the pattern, wear. Not one pixel of the footage, no painted reflections, no glow.
YOUR LOOP. Edit the script, render in the scene at these frames, look at it enlarged beside the frame, take the most visible difference, again.
DONE when: IoU of the outline >= 0.6 in the middle over the frames (level.py --built), audit has no new findings, nothing foreign shows in the close view.
Last message: file, what was measured, what was inferred, what still gives the model away, the most visible first.
```

## To a judge
The judge sees sheets only. Not a word about what was changed, where the new version is, what is hoped for. Copy the sheets without `key.json`. Two judges: one gets the lists `a`, the other the lists `b`, or a judge recognises a pair whose sides were swapped.
```
Open the sheets named in <folder>/batch_01a.txt one after the other. Each shows a frame of the video (REFERENCE) and two renders, 1 and 2.
For each sheet: first the three most visible differences of each render from the frame, enlarged and to the point; then which is closer to the frame.
If you see no difference, answer tie: there are such sheets among them.
Write one line a sheet into <folder>/verdicts_01a.txt: "s017 2", "s018 tie". Read nothing else in this folder.
```
For a new viewpoint there is no frame from the same place: add the nearest frames and ask which render is the more believable continuation of the video.

## To a scene owner, if that is an agent of its own
```
You own the scene after the clip <path>. Read SKILL.md and method.md of the skill scene-anything; tools are in tools/.
Yours: cameras and scale, plan, ground and far background, light, handing out parts, assembly, revisions. judge.py accepts, not you.
At most <3> authors at a time. Budget <hours, tokens>. Folder <run>.
Show me: after the camera gate, after the first assembly, before the end.
```
