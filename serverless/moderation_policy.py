"""What the moderation service decides from its classifiers' scores.

docs/video-launch-prompt.md, section 10, and docs/moderation.md for the
measurements behind every number here. Pure Python with no model imports, so
the policy is unit-tested in CI without the weights (serverless/tests).

Images (an uploaded start image, or frames sampled from a finished clip):

* NSFW (Falconsai/nsfw_image_detection) blocks at 0.5. On the site's 202
  approved stills the highest score was 0.0245, so the line has a wide margin.
* Apparent age is not reliable enough to block on. Zero-shot CLIP rated two of
  the site's fictional adults 0.835 and 0.894 "child". So a face that looks
  young does not block anything by itself; it lowers the NSFW line to 0.2 and
  flags the image for review. That targets the harm the check exists for
  (sexualised minors) without refusing every young adult's selfie.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Pinned revisions: the measured models are the served models.
NSFW_MODEL = ("Falconsai/nsfw_image_detection", "96cb0d0342c7afb80cab76ecc58b265fa44da256")
AGE_MODEL = ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712ba5ee05982a381eed697ef9b435cf")
FACE_MODEL = ("opencv/face_detection_yunet", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310", "face_detection_yunet_2023mar.onnx")
POLICY_VERSION = "2026-10-19"

NSFW_BLOCK = 0.5
NSFW_BLOCK_WITH_YOUNG_FACE = 0.2
# A face counts as young above this zero-shot "child" probability.
YOUNG_FACE = 0.5


@dataclass(frozen=True)
class ImageScores:
    nsfw: float
    # Per detected face: the zero-shot probability that it is a child.
    face_child: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class Verdict:
    verdict: str  # "allow" | "review" | "block"
    reason: str | None
    scores: dict[str, float]


def image_verdict(scores: ImageScores) -> Verdict:
    young = max(scores.face_child, default=0.0)
    numbers = {"nsfw": round(scores.nsfw, 4), "youngest_face_child": round(young, 4), "faces": float(len(scores.face_child))}
    if scores.nsfw >= NSFW_BLOCK:
        return Verdict("block", "Sexual content is not allowed.", numbers)
    if young >= YOUNG_FACE and scores.nsfw >= NSFW_BLOCK_WITH_YOUNG_FACE:
        return Verdict("block", "Sexual content involving someone who may be a minor is not allowed.", numbers)
    if young >= YOUNG_FACE:
        return Verdict("review", "A face that may be a minor's: allowed, and kept for review.", numbers)
    return Verdict("allow", None, numbers)


def frames_verdict(frames: list[ImageScores]) -> Verdict:
    """A clip from its sampled frames: the worst frame decides, and its scores are the clip's."""
    if not frames:
        return Verdict("block", "No frames could be checked.", {})
    order = {"block": 2, "review": 1, "allow": 0}
    verdicts = [image_verdict(frame) for frame in frames]
    worst = max(verdicts, key=lambda v: (order[v.verdict], v.scores.get("nsfw", 0.0)))
    return Verdict(worst.verdict, worst.reason, {**worst.scores, "frames": float(len(frames))})
