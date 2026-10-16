"""Prompt adherence: does a quantized engine still draw what it was asked for?

Speed and "the image is not black" are not enough. The first INT8 engine passed
both and still dropped the subject of half its prompts (ramen became steak,
hiking boots a dog -- docs/int8-prompt-adherence.md). This module is the check
that would have caught it: render a fixed, held-out prompt set through a
candidate and through the fp16 reference at the same seeds, score each image
against its prompt with CLIP, and compare.

Two measures, because a mean alone hides a few total misses among many
near-ties:
  - mean drop: how far the candidate's mean CLIP score falls below fp16's.
  - misses: prompts where the candidate scores far below fp16 on the same seed,
    which is what "the subject went missing" looks like to CLIP.

GPU-only for scoring (CLIP ViT-L/14); the prompt set and the verdict logic are
plain Python so they can be tested on a laptop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Held out: none of these is in capture_calib.PROMPTS, so a recipe cannot pass by
# having seen them. Each names a concrete subject CLIP can check, across the
# kinds of images people make (products, food, animals, places, people).
EVAL_PROMPTS: tuple[str, ...] = (
    "amber glass serum bottle with a dropper on wet black slate, water droplets, studio product photo",
    "wireless earbuds case open on a pale blue background, clean tech product photo",
    "pair of hiking boots on a mossy rock by a mountain stream, outdoor gear photo",
    "red fox curled up asleep in the snow, wildlife photography",
    "colourful sushi platter on black slate, overhead, food photography",
    "red lipstick tube standing on a glossy red surface, beauty advertising photo",
    "a hot air balloon over a canyon at sunrise, travel photography",
    "ginger cat asleep on a windowsill in a sunbeam, pet photography",
    "a vintage tram on a steep street in lisbon, golden hour",
    "stack of pancakes with blueberries and maple syrup, food photography",
    "mechanical keyboard with pastel keycaps on a desk, top down photo",
    "snow leopard on a rocky ledge in falling snow, telephoto wildlife photo",
    "a surfer riding a turquoise wave, action sports photography",
    "glass teapot of green tea with steam on a wooden table, soft light",
    "a yellow taxi on a rainy new york street at night, neon reflections",
    "an astronaut's helmet on a desk next to a coffee mug, product photo",
)

#: The cinematic shapes the engines also serve (decision 21). The gate renders
#: the first WIDE_PROMPTS prompts at each, so no shape ships unjudged.
WIDE_SIZES: tuple[tuple[int, int], ...] = ((1536, 640), (1344, 768), (768, 1344))
WIDE_PROMPTS = 6

EVAL_SEED = 20261014
EVAL_STEPS = 30
EVAL_GUIDANCE = 6.5

# Gate thresholds, in CLIP-score points (100 x cosine). Set from the recipe probe
# (serverless/modal_diag.py::compare_recipes, 2026-10-14): fp16 averages 29.2 on
# these prompts; the shipped "max" recipe averaged 18.9 and dropped 15 of 16 prompts
# by 6-21 points each; the good recipes held the mean within 0.1. A near-identical
# image can still swing ~4 points on one prompt, so a miss is a drop of more than 5,
# and one is tolerated.
MAX_MEAN_DROP = 1.0
MISS_DROP = 5.0
MAX_MISSES = 1

CLIP_MODEL = "openai/clip-vit-large-patch14"


@dataclass
class Verdict:
    reference_mean: float
    candidate_mean: float
    misses: list[str] = field(default_factory=list)
    # Median denoise time per image, when measured (the TRT gate measures it; the
    # PyTorch recipe probe runs fake quantization, whose speed means nothing).
    reference_ms: float | None = None
    candidate_ms: float | None = None
    #: How many misses are tolerated: MAX_MISSES per 16 judged images.
    max_misses: int = MAX_MISSES
    #: "faster" for a quantized engine (its reason to exist); "no-slower" for a
    #: rebuild of the reference itself, allowed 3% for measurement noise.
    speed_rule: str = "faster"

    @property
    def mean_drop(self) -> float:
        return self.reference_mean - self.candidate_mean

    @property
    def faster(self) -> bool:
        """A quantized engine exists to be faster; one that is not has no reason to ship."""
        if self.reference_ms is None or self.candidate_ms is None:
            return True
        if self.speed_rule == "no-slower":
            return self.candidate_ms <= self.reference_ms * 1.03
        return self.candidate_ms < self.reference_ms

    @property
    def passed(self) -> bool:
        return self.mean_drop <= MAX_MEAN_DROP and len(self.misses) <= self.max_misses and self.faster

    def summary(self) -> str:
        state = "PASS" if self.passed else "FAIL"
        speed = ""
        if self.reference_ms is not None and self.candidate_ms is not None:
            speed = (f"; denoise {self.candidate_ms:.0f} ms vs fp16 {self.reference_ms:.0f} ms"
                     f" ({self.reference_ms / self.candidate_ms:.2f}x)")
        return (f"{state}: CLIP {self.candidate_mean:.2f} vs fp16 {self.reference_mean:.2f} "
                f"(drop {self.mean_drop:+.2f}, limit {MAX_MEAN_DROP}); "
                f"{len(self.misses)} misses of >{MISS_DROP} (limit {self.max_misses})" + speed
                + (": " + " | ".join(self.misses) if self.misses else ""))


def judge(prompts: list[str] | tuple[str, ...], reference: list[float], candidate: list[float],
          reference_ms: float | None = None, candidate_ms: float | None = None,
          speed_rule: str = "faster") -> Verdict:
    """Compare per-image CLIP scores of a candidate against the fp16 reference."""
    if not (len(prompts) == len(reference) == len(candidate)) or not prompts:
        raise ValueError("need one reference and one candidate score per prompt")
    misses = [p for p, r, c in zip(prompts, reference, candidate) if r - c > MISS_DROP]
    return Verdict(
        reference_mean=sum(reference) / len(reference),
        candidate_mean=sum(candidate) / len(candidate),
        misses=misses,
        reference_ms=reference_ms,
        candidate_ms=candidate_ms,
        max_misses=MAX_MISSES * max(1, round(len(prompts) / 16)),
        speed_rule=speed_rule,
    )


class ClipScorer:
    """CLIP ViT-L/14 image-text similarity, 100 x cosine. Load once, score many."""

    def __init__(self, device: str = "cuda") -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

    def scores(self, images: list, prompts: list[str] | tuple[str, ...]) -> list[float]:
        import torch

        out: list[float] = []
        for image, prompt in zip(images, prompts):
            inputs = self.proc(text=[prompt], images=image.convert("RGB"), return_tensors="pt",
                               padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                result = self.model(**inputs)
            ie = result.image_embeds / result.image_embeds.norm(dim=-1, keepdim=True)
            te = result.text_embeds / result.text_embeds.norm(dim=-1, keepdim=True)
            out.append(100.0 * float((ie * te).sum(dim=-1).item()))
        return out

    def close(self) -> None:
        import torch

        del self.model
        torch.cuda.empty_cache()


def contact_sheet(rows: dict[str, list], tile: int = 192):
    """One row per label, one column per prompt -- for a person to look at."""
    from PIL import Image, ImageDraw

    labels = list(rows)
    cols = max(len(v) for v in rows.values())
    pad = 150
    sheet = Image.new("RGB", (pad + cols * tile, len(labels) * tile), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, label in enumerate(labels):
        draw.text((8, r * tile + tile // 2 - 6), label, fill=(240, 240, 240))
        for c, image in enumerate(rows[label]):
            sheet.paste(image.convert("RGB").resize((tile, tile)), (pad + c * tile, r * tile))
    return sheet


def render_engine(engine_dir, engine: str, prompts=EVAL_PROMPTS, inference_dir=None,
                  size: tuple[int, int] = (1024, 1024)) -> tuple[list, float]:
    """Render the prompts through a TensorRT bundle with the serving plane's own code.

    The gate judges the engine a customer would get, so it goes through
    inference/pipelines.TensorRTBackend -- tokenizers, scheduler, dtype casts and
    all -- not a re-implementation that could disagree with it. Returns the images
    and the median warm denoise time (the first, cold image is left out).
    """
    import base64
    import gc
    import io
    import statistics
    import sys
    from pathlib import Path

    import torch
    from PIL import Image

    inference_dir = Path(inference_dir or Path(__file__).resolve().parent.parent / "inference")
    if str(inference_dir) not in sys.path:
        sys.path.insert(0, str(inference_dir))
    from pipelines import Serving, TensorRTBackend  # inference/pipelines.py
    from schemas import GenerationParams, Variant

    backend = TensorRTBackend(Path(engine_dir), max_resident=1)
    variant = Variant.model_construct(id=engine, label=engine)
    images, warm_ms = [], []
    for prompt in prompts:
        params = GenerationParams(prompt=prompt, variant_id=engine, steps=EVAL_STEPS,
                                  guidance=EVAL_GUIDANCE, seed=EVAL_SEED, width=size[0], height=size[1])
        out = backend.generate(variant, Serving(engine=engine), params, lambda _event: None)
        raw = base64.b64decode(out.image_url.split(",", 1)[1])
        images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        if not out.cold:
            warm_ms.append(out.denoise_ms)
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    return images, statistics.median(warm_ms)


def gate(candidate_dir, candidate: str, reference_dir, reference: str = "fp16-base", rebuild: bool = False):
    """Judge a bundle (<candidate_dir>/<candidate>/) against the fp16 reference bundle.

    Square at all EVAL_PROMPTS, and -- when the reference serves them -- each
    WIDE_SIZES shape at the first WIDE_PROMPTS, at the same seed. A quantized
    candidate must keep the CLIP score and be faster.

    `rebuild` judges a new build of the reference itself (fp16 gaining wide
    shapes): compared square-only against the live bundle, which may not serve
    the wide shapes yet, and allowed to be no slower rather than faster. Its wide
    renders must still score like its square ones -- an engine that renders a
    shape as garbage does not ship.

    Returns (verdict, contact sheet, scores keyed "reference"/"candidate" by
    shape). serverless/modal_build.py refuses to promote a failing bundle.
    """
    def wide_sizes(engine_dir, engine):
        import json
        from pathlib import Path

        meta = Path(engine_dir) / engine / "metadata.json"
        served = json.loads(meta.read_text()).get("sizes", [[1024, 1024]]) if meta.is_file() else [[1024, 1024]]
        return [size for size in WIDE_SIZES if list(size) in served]

    square_ref, reference_ms = render_engine(reference_dir, reference)
    square_cand, candidate_ms = render_engine(candidate_dir, candidate)
    shapes = wide_sizes(candidate_dir, candidate)
    compare = [] if rebuild else [size for size in shapes if size in wide_sizes(reference_dir, reference)]
    wide_prompts = EVAL_PROMPTS[:WIDE_PROMPTS]
    wide_ref = {size: render_engine(reference_dir, reference, wide_prompts, size=size)[0] for size in compare}
    wide_cand = {size: render_engine(candidate_dir, candidate, wide_prompts, size=size)[0] for size in shapes}

    scorer = ClipScorer()
    key = lambda size: f"{size[0]}x{size[1]}"  # noqa: E731
    scores = {
        "reference": {"1024x1024": scorer.scores(square_ref, EVAL_PROMPTS),
                      **{key(size): scorer.scores(images, wide_prompts) for size, images in wide_ref.items()}},
        "candidate": {"1024x1024": scorer.scores(square_cand, EVAL_PROMPTS),
                      **{key(size): scorer.scores(images, wide_prompts) for size, images in wide_cand.items()}},
    }
    scorer.close()

    judged = ["1024x1024", *(key(size) for size in compare)]
    prompts = [p for shape in judged for p in (EVAL_PROMPTS if shape == "1024x1024" else wide_prompts)]
    verdict = judge(prompts,
                    [s for shape in judged for s in scores["reference"][shape]],
                    [s for shape in judged for s in scores["candidate"][shape]],
                    reference_ms=reference_ms, candidate_ms=candidate_ms,
                    speed_rule="no-slower" if rebuild else "faster")
    if rebuild:
        square = sum(scores["candidate"]["1024x1024"]) / len(EVAL_PROMPTS)
        for size in shapes:
            wide = scores["candidate"][key(size)]
            if square - sum(wide) / len(wide) > MISS_DROP:
                verdict.misses.append(f"{key(size)} renders score {square - sum(wide) / len(wide):.1f} below square")
                verdict.max_misses = min(verdict.max_misses, len(verdict.misses) - 1)

    rows = {f"{reference} 1024": square_ref, f"{candidate} 1024": square_cand}
    for size in shapes:
        if size in wide_ref:
            rows[f"{reference} {key(size)}"] = wide_ref[size]
        rows[f"{candidate} {key(size)}"] = wide_cand[size]
    return verdict, contact_sheet(rows), scores
