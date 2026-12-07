# Configuration

[Back to the README](../README.md)

## Settings

| Setting | How | Default |
|---|---|---|
| Where data goes | `LF_DATA_DIR` env var, or `"data_dir"` in `local_settings.json` | `./data` |
| Video folders to index | `"video_dirs"` in `local_settings.json` | `videos/`, `data/videos`, `data/ObjectTracking` |
| CLIP weights folder | `"clip_dir"` in `local_settings.json` (must end in `clip`) | `data/models/clip` |
| Closed-set detector | `LF_DETECTOR`: `yolo` (YOLOv8-seg, AGPL-3.0) or `dfine` (D-FINE, Apache-2.0) | `yolo` |
| D-FINE size | `LF_DFINE`: a Hugging Face id, e.g. `ustc-community/dfine-xlarge-obj2coco` | D-FINE-L |
| Open-vocabulary detector | `LF_OPENVOCAB`: `world` (YOLO-World, AGPL-3.0) or `owlv2` (OWLv2, Apache-2.0, slower) | `world` |
| OWLv2 size / threshold / frames | `LF_OWL` (e.g. `google/owlv2-large-patch14-ensemble`), `LF_OWL_CONF`, `LF_OWL_EVERY` | base / 0.15 / every frame |
| Detector input size | `LF_IMGSZ` (1280 finds far more small and distant items; up to ~4x slower) | 640 |
| Text-image search model | `LF_CLIP`: `siglip2` (SigLIP 2, Apache-2.0) or an OpenAI CLIP name | CLIP ViT-L/14@336px |
| Photo search model | `LF_DINO`: `dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14` | `dinov2_vits14` |
| App password and address | `LF_PASSWORD` (any user name, this password), `LF_HOST`, `LF_PORT` | none, 127.0.0.1:5000 |

`local_settings.json` (not committed) is for your machine's folders, for example to keep everything on another drive:

```json
{"data_dir": "D:/lost_and_found_data", "video_dirs": ["D:/footage/cam1", "D:/footage/cam2"]}
```

Every video in a folder is one camera, named `<folder>_<file>`.

## Live cameras

`cameras.json` lists the cameras (it is not committed, since real camera URLs contain passwords):

```json
[
  {"name": "lobby",  "source": "rtsp://user:password@192.168.1.20:554/stream1"},
  {"name": "webcam", "source": 0},
  {"name": "demo",   "source": "videos/4750061-hd_1920_1080_30fps.mp4", "loop": true}
]
```

A video file plays at real speed as if it were a camera (`"loop": true` repeats it; it is indexed on its first
pass only). `"static": false` turns off the left-object detector, for moving or very crowded views.

Each camera's newest frame is processed (never falling behind), items are written to the index every 3 seconds,
and the footage is recorded (H.264, rolling 12 hours) so every result has a clip. On a laptop RTX 4050 with the
default setup, each camera gets about 1 analysed frame per second with two cameras.
