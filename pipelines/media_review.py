"""Round review for media production (docs/frontend-rebuild-prompt.md, 18.10).

Scores and checks what serverless/modal_media.py and web/scripts/media/stills.mts
rendered into web/.media-work, and draws the contact sheets the founder picks
from at gate 2. Runs on a laptop: CLIP on Apple's GPU (or CPU), ffmpeg locally.

    python pipelines/media_review.py score              # CLIP every still against its prompt
    python pipelines/media_review.py loops              # loop checks + preview clips
    python pipelines/media_review.py originals          # each icon's source image, from Commons
    python pipelines/media_review.py sheets --round 1   # labelled sheets + README

`score` writes each still's CLIP score into the .json beside it. `loops` writes
loops.json (per candidate: the largest frame-to-frame jump against the median,
the seam against a typical step, the flash check) and a small H.264 preview per
candidate. `sheets` reads both, plus picks.json -- the recommended pick per shot
(a file stem, a seed, a loop candidate like "c1", or a list of them) and its
one-line reason, written by whoever curated the round -- and draws
docs/media/review/round-<n>/<group>.jpg with every candidate labelled with its
seed and CLIP score and the picks marked. A shot that reimagines an icon
(scripts/media/icons.json) starts its row with the icon's original, fetched
by `originals`, so likeness is judged against the real thing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "web" / ".media-work"
SHOTS = json.loads((ROOT / "web" / "scripts" / "media" / "shots.json").read_text())["shots"]
ICONS = {icon["id"]: icon for icon in json.loads((ROOT / "web" / "scripts" / "media" / "icons.json").read_text())["icons"]}
ORIGINALS = WORK / "originals"
GROUPS = {
    "A": "Stage: hero Resolve shots",
    "B": "Same-quality pairs (Fast against Max, same seed)",
    "C": "Modes: one prompt, every mode",
    "D": "Typography (Sharp, FLUX)",
    "E": "Feed and model rows",
    "F": "Motion loops",
}


def _stills(shot: dict) -> list[Path]:
    folder = WORK / shot["id"]
    return sorted(folder.glob("*.png")) if folder.is_dir() else []


def score() -> None:
    import torch

    sys.path.insert(0, str(ROOT / "pipelines"))
    from adherence import ClipScorer
    from PIL import Image

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    scorer = ClipScorer(device=device)
    for shot in SHOTS:
        for png in _stills(shot):
            meta_path = png.with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            if "clip" in meta and meta.get("clipPrompt") == meta["prompt"]:
                continue
            meta["clip"] = round(scorer.scores([Image.open(png)], [meta["prompt"]])[0], 2)
            meta["clipPrompt"] = meta["prompt"]
            meta_path.write_text(json.dumps(meta, indent=2))
            print(f"{shot['id']} {png.stem}: CLIP {meta['clip']}")


def originals() -> None:
    """Each icon's source file from Wikimedia Commons, 1600 px wide, into .media-work/originals/<icon>.jpg."""
    import time
    import urllib.parse
    import urllib.request

    ORIGINALS.mkdir(parents=True, exist_ok=True)
    agent = {"User-Agent": "centshot-media-review/1.0 (https://centshot.ai)"}

    def get(url: str):
        # Wikimedia only, over https: the API, and the thumbnail URLs its answers name.
        if not url.startswith(("https://commons.wikimedia.org/", "https://upload.wikimedia.org/", "https://thumb.wikimedia.org/")):
            raise ValueError(f"not a Wikimedia URL: {url}")
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected -- https to Wikimedia's hosts only, checked above
        return urllib.request.urlopen(urllib.request.Request(url, headers=agent))
    for icon in ICONS.values():
        target = ORIGINALS / f"{icon['id']}.jpg"
        if target.exists():
            continue
        query = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url",
                                        "iiurlwidth": 1600, "titles": icon["source"]["file"]})
        with get(f"https://commons.wikimedia.org/w/api.php?{query}") as response:
            [page] = json.load(response)["query"]["pages"].values()
        with get(page["imageinfo"][0]["thumburl"]) as response:
            target.write_bytes(response.read())
        print(f"{icon['id']}: {target}")
        time.sleep(0.5)  # Commons asks clients to keep requests serial and slow


def pairs() -> dict:
    """B shots: Fast against Max at each seed, by mean absolute pixel difference.
    The rule (18.5 B) shows the pair with the median difference, never the closest."""
    import numpy
    from PIL import Image

    out = {}
    for shot in (s for s in SHOTS if s["group"] == "B"):
        rows = []
        for fast in sorted((WORK / shot["id"]).glob("fast-*.png")):
            seed = int(fast.stem.split("-")[1])
            peer = fast.with_name(f"max-{seed}.png")
            if not peer.exists():
                continue
            a = numpy.asarray(Image.open(fast).convert("RGB"), dtype=numpy.float64)
            b = numpy.asarray(Image.open(peer).convert("RGB"), dtype=numpy.float64)
            rows.append({"seed": seed, "difference": round(float(numpy.abs(a - b).mean()), 2)})
        rows.sort(key=lambda row: row["difference"])
        median = rows[(len(rows) - 1) // 2] if rows else None  # the lower median of an even count
        out[shot["id"]] = {"pairs": rows, "median": median}
    return out


def _frame_difference(a, b) -> float:
    import numpy

    return float(numpy.abs(numpy.asarray(a, dtype=numpy.float64) - numpy.asarray(b, dtype=numpy.float64)).mean())


def loops() -> None:
    from PIL import Image

    report = {}
    for shot in (s for s in SHOTS if s["group"] == "F"):
        for candidate in sorted((WORK / shot["id"]).glob("c*")):
            meta = json.loads((candidate / "meta.json").read_text())
            frames = sorted((candidate / "frames").glob("f_*.jpg"))
            small = [Image.open(f).convert("RGB").resize((256, 256)) for f in frames]
            luma = [sum(im.convert("L").getdata()) / (256 * 256 * 255) for im in small]
            steps = [_frame_difference(small[k - 1], small[k]) for k in range(1, len(small))]
            seam = _frame_difference(small[-1], small[0])
            typical = statistics.median(steps)
            # Flashes (WCAG 2.3.1): more than three luminance swings of over 10% in any second at 24 fps.
            swings = [k for k in range(1, len(luma)) if abs(luma[k] - luma[k - 1]) > 0.1]
            flashes = max((sum(1 for t in swings if s <= t < s + 24) for s in swings), default=0)
            report[f"{shot['id']}/{candidate.name}"] = {
                "kind": meta["kind"], "seeds": meta["seeds"], "frames": len(frames), "gpuSeconds": meta["gpuSeconds"],
                "medianStep": round(typical, 2), "largestStep": round(max(steps), 2),
                "popping": round(max(steps) / typical, 2), "seam": round(seam, 2),
                "seamRatio": round(seam / typical, 2), "flashSwingsPerSecond": flashes,
            }
            # A small H.264 preview for review, morph keys held half a second as the encode will.
            hold = set(meta.get("keys", [])) if meta["kind"] == "concept-morph" else set()
            listing = candidate / "preview.concat"
            lines = []
            for k, f in enumerate(frames):
                for _ in range(12 if k in hold else 1):
                    lines.append(f"file '{f}'\nduration {1 / 24:.6f}")
            lines.append(f"file '{frames[-1]}'")
            listing.write_text("\n".join(lines) + "\n")
            width = 512 if meta["width"] >= meta["height"] else 288
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                            "-i", str(listing), "-vf", f"fps=24,scale={width}:-2:flags=lanczos", "-an",
                            "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(candidate / "preview.mp4")], check=True)
            print(shot["id"], candidate.name, report[f"{shot['id']}/{candidate.name}"])
    (WORK / "loops.json").write_text(json.dumps(report, indent=2))


def sheets(round_: int) -> None:
    from PIL import Image, ImageDraw, ImageFont

    out = ROOT / "docs" / "media" / "review" / f"round-{round_}"
    out.mkdir(parents=True, exist_ok=True)
    picks = json.loads((out / "picks.json").read_text()) if (out / "picks.json").exists() else {}
    loop_report = json.loads((WORK / "loops.json").read_text()) if (WORK / "loops.json").exists() else {}
    font = ImageFont.load_default(size=15)
    height, label = 280, 46
    for group, title in GROUPS.items():
        rows = []
        for shot in (s for s in SHOTS if s["group"] == group):
            tiles = []
            original = ORIGINALS / f"{shot.get('icon')}.jpg"
            if shot.get("icon") and original.exists():
                tiles.append((original, f"{shot['id']} · original", ICONS[shot["icon"]]["name"], False))
            if group == "F":
                for candidate in sorted((WORK / shot["id"]).glob("c*")):
                    frames = sorted((candidate / "frames").glob("f_*.jpg"))
                    stats = loop_report.get(f"{shot['id']}/{candidate.name}", {})
                    for k in (0, len(frames) // 3, 2 * len(frames) // 3):
                        text = f"{shot['id']} {candidate.name} · frame {k}"
                        sub = f"pop {stats.get('popping', '?')}x · seam {stats.get('seamRatio', '?')}x" if k == 0 else ""
                        tiles.append((frames[k], text, sub, picks.get(shot["id"], {}).get("pick") == candidate.name))
            else:
                for png in _stills(shot):
                    meta = json.loads(png.with_suffix(".json").read_text())
                    mode, seed = png.stem.split("-")
                    chosen = picks.get(shot["id"], {}).get("pick")
                    chosen = chosen if isinstance(chosen, list) else [chosen]
                    picked = png.stem in chosen or seed in chosen
                    tiles.append((png, f"{shot['id']} · {mode} · {seed}", f"CLIP {meta.get('clip', '?')}", picked))
            if any(not str(path).startswith(str(ORIGINALS)) for path, *_ in tiles):
                rows.append(tiles)
        if not rows:
            continue
        rendered_rows = []
        for tiles in rows:
            images = []
            for path, text, sub, picked in tiles:
                image = Image.open(path).convert("RGB")
                image = image.resize((round(image.width * height / image.height), height), Image.LANCZOS)
                tile = Image.new("RGB", (image.width, height + label), "#0f0f0f")
                tile.paste(image, (0, 0))
                draw = ImageDraw.Draw(tile)
                if picked:
                    draw.rectangle((0, 0, image.width - 1, height - 1), outline="#3d5afe", width=6)
                    text = "PICK · " + text  # the sheet font has no star glyph
                draw.text((8, height + 5), text, fill="#f5f5f5", font=font)
                draw.text((8, height + 25), sub, fill="#9a9a9a", font=font)
                images.append(tile)
            width = sum(im.width for im in images) + 8 * (len(images) - 1)
            row = Image.new("RGB", (width, height + label), "#0f0f0f")
            x = 0
            for im in images:
                row.paste(im, (x, 0))
                x += im.width + 8
            rendered_rows.append(row)
        sheet_width = max(r.width for r in rendered_rows)
        sheet = Image.new("RGB", (sheet_width, sum(r.height + 12 for r in rendered_rows) + 44), "#0f0f0f")
        ImageDraw.Draw(sheet).text((8, 12), f"Round {round_} · {group}. {title}", fill="#f5f5f5",
                                   font=ImageFont.load_default(size=22))
        y = 44
        for r in rendered_rows:
            sheet.paste(r, (0, y))
            y += r.height + 12
        if sheet.width > 4000:
            sheet = sheet.resize((4000, round(sheet.height * 4000 / sheet.width)), Image.LANCZOS)
        sheet.save(out / f"{group}.jpg", quality=86)
        print(f"{out / f'{group}.jpg'}: {len(rendered_rows)} shots")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("originals", "score", "pairs", "loops", "sheets"))
    parser.add_argument("--round", default="1", help="names docs/media/review/round-<round>/")
    args = parser.parse_args()
    if args.command == "originals":
        originals()
    elif args.command == "score":
        score()
    elif args.command == "pairs":
        print(json.dumps(pairs(), indent=2))
    elif args.command == "loops":
        loops()
    else:
        sheets(args.round)


if __name__ == "__main__":
    main()
