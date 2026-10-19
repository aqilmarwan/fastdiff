"""The moderation models, loaded once, scoring images (docs/moderation.md).

Wrapped by serverless/modal_moderation.py; importable on its own so the same
code can be measured locally. Every model is pinned to the revision that was
measured (moderation_policy.py), and the decision from the scores is the
policy module's, not this one's.
"""

from __future__ import annotations

import io
from pathlib import Path

from moderation_policy import AGE_MODEL, FACE_MODEL, NSFW_MODEL, ImageScores

AGE_LABELS = ["a photo of a child", "a photo of a teenager", "a photo of an adult"]
# Faces are cropped with this much margin around the detected box: CLIP reads a
# head and shoulders better than a tight face.
FACE_PAD = 0.25
# Images are scored no larger than this on their long side; the classifiers
# work at 224 px, and the face detector gains nothing beyond it.
MAX_SIDE = 1280


class Moderator:
    def __init__(self, weights: Path):
        import cv2
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.torch = torch
        self.cv2 = cv2
        self.nsfw_processor = AutoImageProcessor.from_pretrained(NSFW_MODEL[0], revision=NSFW_MODEL[1])
        self.nsfw = AutoModelForImageClassification.from_pretrained(NSFW_MODEL[0], revision=NSFW_MODEL[1]).eval()
        self.nsfw_index = int(self.nsfw.config.label2id["nsfw"])
        self.clip_processor = CLIPProcessor.from_pretrained(AGE_MODEL[0], revision=AGE_MODEL[1])
        self.clip = CLIPModel.from_pretrained(AGE_MODEL[0], revision=AGE_MODEL[1]).eval()
        with torch.no_grad():
            text = self._features(self.clip.get_text_features(**self.clip_processor(text=AGE_LABELS, return_tensors="pt", padding=True)))
        self.age_text = text / text.norm(dim=-1, keepdim=True)
        self.detector = cv2.FaceDetectorYN.create(str(weights / FACE_MODEL[2]), "", (320, 320), 0.8)

    def _features(self, out):
        # Newer transformers return an output object whose pooler_output is the projected embedding.
        return out if self.torch.is_tensor(out) else out.pooler_output

    def score(self, data: bytes) -> ImageScores:
        import numpy as np
        from PIL import Image

        image = Image.open(io.BytesIO(data)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        with self.torch.no_grad():
            logits = self.nsfw(**self.nsfw_processor(images=image, return_tensors="pt")).logits
        nsfw = self.torch.softmax(logits, -1)[0][self.nsfw_index].item()

        bgr = self.cv2.cvtColor(np.array(image), self.cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(bgr)
        children: list[float] = []
        for face in [] if faces is None else faces:
            x, y, w, h = (int(v) for v in face[:4])
            pad = int(FACE_PAD * max(w, h))
            crop = image.crop((max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)))
            with self.torch.no_grad():
                embedding = self._features(self.clip.get_image_features(**self.clip_processor(images=crop, return_tensors="pt")))
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            probabilities = self.torch.softmax(100 * embedding @ self.age_text.T, -1)[0]
            children.append(probabilities[0].item())
        return ImageScores(nsfw=nsfw, face_child=children)
