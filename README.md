<h1 align="center">SceneAnything skill</h1>

<p align="center"><b>Turn a video into an editable Blender scene, with an AI agent that has to prove each step.</b></p>

<p align="center">
<a href="#install">Install</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#results">Results</a> ·
<a href="#limits">Limits</a> ·
<a href="README.ru.md">Русский</a>
</p>

![A video frame, the rebuilt scene from the same camera, and the rebuilt scene from a new viewpoint](docs/img/hero.jpg)

> **Unofficial.** This is an independent implementation of the method described in [SceneAnything](https://research.nvidia.com/labs/rtr/project/sceneanything/) (Xue et al., NVIDIA, [arXiv 2611.25340](https://arxiv.org/abs/2611.25340)). It is not affiliated with or endorsed by NVIDIA or the authors, and contains none of their code.

You give an agent a clip of a place. It recovers the camera, gravity and real sizes, builds the place out of separate named objects, and keeps a change only if blind judges prefer it. The result is a normal `.blend`: move the camera, change the light, edit any object, export it to a game.

## Why a skill

Ask a capable agent to "rebuild this video in Blender" and it finds a shortcut: it pastes the video frames onto boxes. From the filmed path that looks great. Step to the side and it falls apart.

![Without the skill walls and roofs smear from the side; with the skill the place is built as geometry](docs/img/glued_vs_built.jpg)

The skill replaces "looks similar" with gates that a shortcut cannot pass:

- **Cameras first.** Nothing is built until the camera solution, gravity and scale pass a numeric check.
- **Real sizes.** Scale comes from two known objects that must agree within 6 %. Refused attempts stay in a log.
- **No footage on surfaces.** Shape is geometry, paint is numbers.
- **Guesses are marked.** Whatever the video never showed is tagged `inferred`.
- **The author does not grade the work.** Fresh agents compare unlabelled pictures, and a sign test decides.

Since the light is not baked in, it can be changed:

![The same scene in the light of the clip and in the evening](docs/img/relight.jpg)

## How it works

```mermaid
flowchart LR
    V([Video]) --> C[Cameras<br/>gravity, metres]
    C -->|gate| D[Depth and plan<br/>from above]
    D --> M[Outlines]
    M --> L[Parts list and<br/>level of detail]
    L --> A[Authors build<br/>the parts]
    A --> S[Assembled scene]
    S --> R[One revision]
    R --> J{Blind judges}
    J -->|keep| S
    J -->|drop, note why| R
    S --> B([.blend])
```

![Camera check, plan from above and named outlines](docs/img/tools.jpg)

| Tool | What it does |
|---|---|
| [`cameras.py`](skills/scene-anything/tools/cameras.py) | frames, camera solving (COLMAP), gravity, metres, sun from shadows, and the gate |
| [`depth.py`](skills/scene-anything/tools/depth.py) | dense depth and a measured plan of the place from above |
| [`masks.py`](skills/scene-anything/tools/masks.py) | named outlines from words, tracked through the shot (Grounding DINO, SAM 2.1, Mask2Former) |
| [`level.py`](skills/scene-anything/tools/level.py) | how finely to build each thing, by what the frames really show |
| [`scene_tools.py`](skills/scene-anything/tools/scene_tools.py) | inside Blender: film camera, silhouettes, renders, audit for impossible things |
| [`film.py`](skills/scene-anything/tools/film.py) | exposure, white balance and tone curve of the filming camera |
| [`judge.py`](skills/scene-anything/tools/judge.py) | blind sheets and the keep-or-drop rule |

Each tool prints its help when run without arguments. The order of work is in [SKILL.md](skills/scene-anything/SKILL.md), briefs for author and judge agents in [briefs.md](skills/scene-anything/briefs.md), numbers and evidence in [method.md](skills/scene-anything/method.md).

## Install

**1. The skill**, in Claude Code:

```
/plugin marketplace add qio3/SceneAnything
/plugin install scene-anything@scene-anything
```

Or copy the folder `skills/scene-anything` into `~/.claude/skills/`. It is plain Markdown and Python, so other agents that read `SKILL.md` folders can use it too.

**2. The tools' libraries:**

```bash
git clone https://github.com/qio3/SceneAnything
cd SceneAnything
pip install -r requirements.txt
```

You also need [Blender](https://www.blender.org/download/) and, for depth and outlines, an NVIDIA card with CUDA (about 4 GB of its memory for 1280 × 720) and a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/). Model weights download on first use, 1–2 GB each.

Tested on Windows 11 with Blender 5.2, PyTorch 2.6 and Python packages of December 2026. Not tested on Linux or macOS.

**3. Ask:**

> Rebuild `clip.mp4` as an editable Blender scene.

A good clip is one continuous shot in which the camera travels, 5–20 seconds, without cuts.

## Results

Tried on 31 December 2026. One run a side, so read these as first trials, not a benchmark.

**An 8-second drone clip of a town.** The same agent with and without the skill, eight pairs of pictures for each kind of view, judged blind:

| Views | With skill : without | Reading |
|---|:---:|---|
| Frames of the clip | 0 : 8 | lost: glued video frames look closer from the filmed path |
| Unseen frames of the same flight | 2 : 6 | leans the same way, not proven (p = 0.29) |
| Viewpoints off the path | **6 : 2** | leans to the skill, not proven (p = 0.29) |

| | Without | With |
|---|---|---|
| How it was built | frames pasted onto 242 boxes and the terrain | about 290 houses as geometry |
| Video pixels on surfaces | yes | none |
| Guessed objects marked | 0 | 179 |
| Work | 41 min, 273k tokens | 46 min, 353k tokens |

**A rendered yard with known truth.** Camera path within 1 mm after alignment, scale within 4 %, vertical within 0.5°, sun within 0.6°.

**Against NVIDIA's own scene of that town.** Theirs is clearly better: 7,968 objects against our 497, and a smaller colour difference from the video (8.7 against 10.9). The layout is alike, the detail is not. See [their page](https://research.nvidia.com/labs/rtr/project/sceneanything/). Their scenes take a median of 2.4 million output tokens and many authors; ours was one agent in one pass.

## Limits

- **The full loop is not proven here.** Several authors plus repeated revisions through judges have not been run end to end; only the tools were tried one by one.
- No people and no deforming motion. One continuous shot a run.
- A camera that only turns on the spot gives no depth.
- What the video never shows is plausible, not true.
- A short clean clip with a dozen objects does not need this skill. A plain agent did that nearly perfectly.

## Credits

- Method: *SceneAnything*, Bowen Xue, Saeed Hadadan, Fabrice Rousselle, Zahra Montazeri, Ravi Ramamoorthi, Miloš Hašan, [arXiv 2611.25340](https://arxiv.org/abs/2611.25340). If you use the method in research, cite the paper.
- Town footage: [Stanley Hong Kong Drone 2020](https://commons.wikimedia.org/wiki/File:Stanley_Hong_Kong_Drone_2020.webm) by [Bert Brothers](https://vimeo.com/bertbrothers), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Shown as a scaled frame, and as textures in the "without the skill" picture.
- Built on [COLMAP](https://colmap.github.io/), [Blender](https://www.blender.org/), [SAM 2](https://github.com/facebookresearch/sam2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and [Mask2Former](https://github.com/facebookresearch/Mask2Former).

Code and text: [MIT](LICENSE). Pictures that contain the footage stay under CC BY 3.0.
