# Lost & Found Search

Search CCTV footage for lost items and people by **description** ("purple shopping bag", "little girl in pink")
or by **photo**. Each result shows the camera, the time, and a playable clip of the moment with the item boxed.

Works on recorded videos and live cameras, fully offline: nothing is uploaded.

**Searching for an item:** "yellow shopping bag"

![Searching for "yellow shopping bag": the top matches from all cameras, each with its camera, time and clip](docs/screenshot_items.png)

**Searching for a person:** "person in a red jacket"

![Searching for "person in a red jacket": the top matching people, each with Find on all cameras](docs/screenshot_people.png)

## Highlights

- **Search by words or by photo**, then watch the clip.
- **Find on all cameras**: click a person to see everyone who looks like them, on every camera.
- **Measured, not guessed**: `eval.py` scores every change against 50 hand-labelled items.
- **A most-accurate setup that is free for commercial use** (all Apache-2.0 / MIT models), which on the test
  set detects 47 of the 50 items (default: 38) and ranks the right item first in photo search 67% of the time (default: 42%).

## How it works

```
video frames
  â†’ find:      detectors draw boxes around people and items
  â†’ group:     repeat sightings of the same item become one entry
  â†’ describe:  each item's best views become vectors (numbers that capture its look)
  â†’ index:     items, vectors, camera, time and thumbnail saved in a database
  â†’ search:    your words or photo become a vector; the closest items come back
```

Which model does each step, and why: [docs/MODELS.md](docs/MODELS.md).

## Quick start

Needs Python 3.10+ and, for usable speed, an NVIDIA GPU (it runs on CPU but slowly).

```bash
git clone https://github.com/nadashaker/lost_and_found.git
cd lost_and_found
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # match your GPU, see pytorch.org
pip install -r requirements.txt

python index_videos.py            # index the sample videos (first run downloads ~1.4 GB of models)
python app.py                     # open http://127.0.0.1:5000
```

More sample videos (about 206 MB of mall and street footage, used by the evaluation):
`python download_samples.py`, then `python index_videos.py` again.

Live cameras: copy `cameras.example.json` to `cameras.json`, list your cameras, and run `python live.py` next to
the app. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Two setups

| | Fast (default) | Most accurate |
|---|---|---|
| Items detected (of 50) | 38 | **47** |
| Photo search, right item first | 42% | **67%** |
| Photo search, right item in top 10 | 67% | **83%** |
| Best for | trying it quickly on a laptop | production, on a bigger GPU |
| Licenses | YOLO is AGPL-3.0 | all free for commercial use |

The accurate setup is switched on with environment variables: see [docs/MODELS.md](docs/MODELS.md) for how,
the full results, and why each model was chosen.

## Files

| File | What it does |
|---|---|
| `index_videos.py` | Indexes video files |
| `live.py` | Indexes and records live cameras |
| `app.py` | The search website |
| `detectors.py` | The object detectors |
| `common.py` | Settings, models, and search |
| `store.py` | The index database |
| `eval.py` | Measures accuracy against the labelled items |
| `download_samples.py` | Downloads the extra sample videos |

## Limitations

- **Not enough open data to test on.** No real surveillance camera footage was available, so the models were
  tested on public stock videos (mall and street scenes).
- **No fine-tuning yet.** The models are used as published. Fine-tuning them on real CCTV footage would likely
  improve accuracy, but it wasn't possible here: it needs a stronger GPU and real labelled footage, and neither
  was available.
- Find on all cameras matches by clothes and colours: similar clothes are not proof it is the same person.

## Privacy

This searches people by how they look. Beyond a demo, limit who can open the app (`LF_PASSWORD`), keep recordings
only as long as needed (`RETENTION_HOURS` in `common.py`), and check your local data-protection law.

## Credits

Sample videos from [Pexels](https://www.pexels.com). Models: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
and YOLO-World, [D-FINE](https://github.com/Peterande/D-FINE), [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble),
[OpenAI CLIP](https://github.com/openai/CLIP), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384),
[DINOv2](https://github.com/facebookresearch/dinov2).
