"""Object detectors. Two roles, each with a choice of model:

  closed-set (people + COCO lost items):  LF_DETECTOR = yolo  (YOLOv8-seg, AGPL-3.0, gives masks; default)
                                                        dfine (D-FINE, Apache-2.0, boxes only)
  open-vocabulary (WORLD_CLASSES by name): LF_OPENVOCAB = world (YOLO-World, AGPL-3.0; default)
                                                          owlv2 (OWLv2, Apache-2.0, slower)

OWLv2 is only asked for the words COCO doesn't have (D-FINE already finds bags, phones, laptops, ...: asking twice
gave duplicate boxes and noise). LF_OWL_EVERY=n runs it on every n-th sampled frame only (it is the slowest model).
YOLO-World keeps the full list: it is cheap and makes up for YOLO-seg nano's misses.

Every detector has .source (stored with each sighting), .every (run on every n-th sampled frame) and
.detect(frame) -> [(box xyxy, class name, conf, polygon or None)]. D-FINE, OWLv2 run through Hugging Face
transformers; their weights download into MODELS_DIR/hf.
"""

import os
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.ops import nms

from common import (CLIP_DIR, DETECT_IMGSZ, HF_CACHE, LOST_ITEM_CLASSES, MALL_CLASSES, MODELS_DIR, PERSON, WORLD_CLASSES,
                    device)

YOLO_SEG_WEIGHTS = os.path.join(MODELS_DIR, os.environ.get("LF_SEG", "yolov8n-seg.pt"))
YOLO_WORLD_WEIGHTS = os.path.join(MODELS_DIR, os.environ.get("LF_WORLD", "yolov8s-worldv2.pt"))
DFINE_MODEL = os.environ.get("LF_DFINE", "ustc-community/dfine-large-obj2coco-e25")
OWL_MODEL = os.environ.get("LF_OWL", "google/owlv2-base-patch16-ensemble")

SEG_CONF = 0.35    # closed-set confidence threshold (YOLO-seg and D-FINE)
WORLD_CONF = 0.12  # YOLO-World scores are lower for the same quality of box
OWL_CONF = float(os.environ.get("LF_OWL_CONF", 0.15))  # OWLv2 scores are low too
# Run OWLv2 on every n-th sampled frame. 4 (every 2 s) halved indexing time with D-FINE-X + OWLv2-large but cost
# carried shopping / plastic bags views and made photo search worse on eval/, so the default is every frame.
OWL_EVERY = int(os.environ.get("LF_OWL_EVERY", 1))
WANTED = {PERSON, *LOST_ITEM_CLASSES.values()}
# Open-vocabulary words for OWLv2: the ones the closed-set (COCO) detector can't find, plus the mall words
OWL_CLASSES = [c for c in WORLD_CLASSES if c not in WANTED] + MALL_CLASSES


def _rgb(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _agnostic_nms(boxes, scores, iou):
    """Keep the best box where boxes of any class overlap (like YOLO's agnostic_nms)."""
    if len(boxes) == 0:
        return []
    return nms(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32), iou).tolist()


class YoloSeg:
    source, every = "yolo-seg", 1

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(YOLO_SEG_WEIGHTS)

    def detect(self, frame):
        # Plain detection, not track(): with tracking on, Ultralytics only returns boxes the tracker has
        # confirmed, which silently drops most bags in crowded footage. The indexer does the grouping instead.
        r = self.model.predict(frame, classes=[0] + list(LOST_ITEM_CLASSES), conf=SEG_CONF, agnostic_nms=True,
                               imgsz=DETECT_IMGSZ, verbose=False)[0]
        polygons = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        return [(box, PERSON if cls == 0 else LOST_ITEM_CLASSES[cls], conf, poly)
                for box, cls, conf, poly in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().tolist(),
                                                r.boxes.conf.tolist(), polygons)]


class DFine:
    """D-FINE (DETR-style, COCO classes). Boxes only: the indexer then uses plain crops instead of masked ones."""
    source, every = "d-fine", 1

    def __init__(self):
        from transformers import AutoImageProcessor, DFineForObjectDetection
        self.processor = AutoImageProcessor.from_pretrained(DFINE_MODEL, cache_dir=HF_CACHE)
        self.model = DFineForObjectDetection.from_pretrained(DFINE_MODEL, cache_dir=HF_CACHE).to(device).eval()
        self.names = {i: name for i, name in self.model.config.id2label.items() if name in WANTED}

    @torch.no_grad()
    def detect(self, frame):
        h, w = frame.shape[:2]
        inputs = self.processor(images=_rgb(frame), size={"height": DETECT_IMGSZ, "width": DETECT_IMGSZ},
                                return_tensors="pt").to(device)
        r = self.processor.post_process_object_detection(self.model(**inputs), target_sizes=[(h, w)],
                                                         threshold=SEG_CONF)[0]
        boxes, scores, labels = r["boxes"].cpu().numpy(), r["scores"].tolist(), r["labels"].tolist()
        keep = [i for i, label in enumerate(labels) if label in self.names]
        keep = [keep[i] for i in _agnostic_nms(boxes[keep], [scores[i] for i in keep], 0.7)]
        return [(boxes[i], self.names[labels[i]], scores[i], None) for i in keep]


class YoloWorld:
    source, every = "yolo-world", 1

    def __init__(self):
        """It encodes class names with CLIP; point it at the existing weights."""
        import ultralytics.nn.text_model as text_model
        from ultralytics import YOLO
        text_model.WEIGHTS_DIR = Path(CLIP_DIR).parent
        self.model = YOLO(YOLO_WORLD_WEIGHTS)
        self.model.set_classes(WORLD_CLASSES)

    def detect(self, frame):
        r = self.model.predict(frame, conf=WORLD_CONF, agnostic_nms=True, imgsz=DETECT_IMGSZ, verbose=False)[0]
        return [(box, WORLD_CLASSES[cls], conf, None) for box, cls, conf in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())]


class Owlv2:
    """OWLv2: open-vocabulary detection from text queries (one box per image patch, scored against every query)."""
    source, every = "owlv2", OWL_EVERY

    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = Owlv2Processor.from_pretrained(OWL_MODEL, cache_dir=HF_CACHE)
        self.model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL, cache_dir=HF_CACHE, dtype=dtype)
        self.model = self.model.to(device).eval()
        self.dtype = dtype
        self.text = self.processor(text=[[f"a photo of a {c}" for c in OWL_CLASSES]], return_tensors="pt").to(device)

    @torch.no_grad()
    def detect(self, frame):
        h, w = frame.shape[:2]
        pixels = self.processor(images=_rgb(frame), return_tensors="pt")["pixel_values"].to(device, self.dtype)
        out = self.model(pixel_values=pixels, input_ids=self.text["input_ids"],
                         attention_mask=self.text["attention_mask"])
        scores, labels = torch.sigmoid(out.logits[0].float()).max(dim=-1)
        keep = scores >= OWL_CONF
        # Boxes are (cx, cy, w, h) relative to the image padded at the bottom/right to a square
        cx, cy, bw, bh = (out.pred_boxes[0][keep].float() * max(h, w)).unbind(-1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
        boxes = boxes.clamp(min=0).minimum(torch.tensor([w, h, w, h], device=boxes.device)).cpu().numpy()
        scores, labels = scores[keep].tolist(), labels[keep].tolist()
        return [(boxes[i], OWL_CLASSES[labels[i]], scores[i], None) for i in _agnostic_nms(boxes, scores, 0.5)]


def load_detectors():
    """(closed-set detector, open-vocabulary detector) chosen by LF_DETECTOR and LF_OPENVOCAB."""
    closed = {"yolo": YoloSeg, "dfine": DFine}[os.environ.get("LF_DETECTOR", "yolo")]
    open_vocab = {"world": YoloWorld, "owlv2": Owlv2}[os.environ.get("LF_OPENVOCAB", "world")]
    return closed(), open_vocab()
