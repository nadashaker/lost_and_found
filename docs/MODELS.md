# Models: what each one does, and why they changed

[Back to the README](../README.md)

## How the models work together

1. **Find things in each frame.** A closed-set detector finds people and common objects (YOLOv8n-seg, or D-FINE).
   An open-vocabulary detector finds things by name, such as wallet, keys or shopping bag (YOLO-World, or OWLv2).
   A static-object detector (no AI: background subtraction) finds things that appeared and stayed still.
2. **Group repeat sightings.** CLIP ViT-B/32 checks whether a box shows an item seen a moment ago, so each item is
   stored once, not once per frame.
3. **Describe each item.** Its best views are turned into vectors: a text-image model (CLIP ViT-L/14, or SigLIP 2)
   for text search, and DINOv2 together with it for photo search.
4. **Search.** Your words or photo become a vector, and the closest items in the index are returned.

## The two setups

| | Fast (default) | Most accurate (free for commercial use) |
|---|---|---|
| Find common objects and people | YOLOv8n-seg | D-FINE-X, at 1280 px |
| Find things by name (wallet, shopping bag, stroller…) | YOLO-World | OWLv2-large |
| Text search | CLIP ViT-L/14 | SigLIP 2 (so400m) |
| Photo search | DINOv2-small + CLIP | DINOv2-large + SigLIP 2 |
| Items found (of 50 labelled) | 45 | **50** |
| Photo search: right item 1st / in top 10 / MRR | 42% / 67% / 0.55 | **67% / 83% / 0.70** |
| Best for | trying it quickly on a laptop | production, on a bigger GPU |
| Licenses | YOLO: AGPL-3.0 | all Apache-2.0 / MIT |

MRR (mean reciprocal rank) averages 1 / rank of the right item: 1.0 means always first. These numbers come from a
50-item test set. The accurate setup was measured before the last two speed changes (below); run `eval.py` on your
own index to confirm.

To use the most accurate setup, set these before indexing **and** before starting the app (the app must use the
search models the index was built with):

```bash
# PowerShell: $env:LF_DETECTOR="dfine"; ... (one per line)    Linux/macOS: export LF_DETECTOR=dfine ...
LF_DETECTOR=dfine  LF_DFINE=ustc-community/dfine-xlarge-obj2coco  LF_IMGSZ=1280
LF_OPENVOCAB=owlv2 LF_OWL=google/owlv2-large-patch14-ensemble
LF_CLIP=siglip2    LF_DINO=dinov2_vitl14
```

These models download from Hugging Face on first use (about 8 GB). For live cameras with this setup, plan on a
GPU with 24 GB or more.

## Why the models changed

1. **License.** YOLOv8 and YOLO-World are AGPL-3.0: a closed commercial product built on them must publish its
   source or buy an Ultralytics license. D-FINE, OWLv2, SigLIP 2 and DINOv2 are Apache-2.0 (CLIP is MIT), so the
   accurate setup can be used commercially, offline, for free.
2. **Detection was the first bottleneck.** An item the detectors miss can never be found by any search. YOLOv8n
   found 43 of the 50 labelled items on its own; D-FINE-L found 48, and D-FINE-X at 1280 px found all 50.
3. **Then text search was the bottleneck.** With every item detected, a better detector no longer improved text
   search: the limit was CLIP on small, blurry CCTV crops. SigLIP 2 ranked the right items higher than CLIP on the
   same detections.
4. **Photo search gained from plain crops.** DINOv2 matched photos much better on D-FINE's plain crops than on
   YOLO's masked crops (DINOv2-small alone: 0.46 → 0.69 MRR), and DINOv2-large did best (0.72).

## Tried and left out

- **OWLv2 on every 4th frame only**: indexing twice as fast, but carried bags got fewer, worse views and photo
  search got worse. It runs on every frame by default (`LF_OWL_EVERY` to change).
- **More words for the open-vocabulary detector**: strollers and shopping carts are found reliably, so OWLv2 looks
  for them. Clothing was almost always being worn, "watch" and "toy" matched shop displays and kiddie rides, and
  passports, power banks and earbuds are too small to see from a ceiling camera. YOLO-World keeps its original
  words: adding these changed how it labelled bags.
- **Colour and category boosts** on text search no longer help with the bigger models, so they are off.

## Speed changes that kept accuracy

Each item crop goes through the search model once instead of twice, OWLv2 is only asked for the words D-FINE can't
find, and frames that are not analysed are skipped without decoding them. With the default setup, indexing the eval
videos went from 7 min 15 s to 3 min 56 s with the same scores.
