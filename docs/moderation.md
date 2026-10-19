# Moderation: what checks what, and why these models

Written 2026-10-19 for the video launch (`docs/video-launch-prompt.md`, section 10 and
decision 18: self-hosted open classifiers). Every number below was measured on this
site's own media and prompts, and every model is pinned to the revision measured.

## What is checked, where

| What | When | How | Code |
|---|---|---|---|
| A prompt | Before anything is charged | Word rules, in the web app | `web/lib/moderation/rules.ts` |
| An uploaded start image | Before it can be animated | NSFW + faces + apparent age | `web/lib/video/uploads.ts` -> image service |
| A finished clip | Before it is delivered | The same image check on sampled frames | GPU apps -> image service (contract: `docs/video-launch-prompt.md` 13) |

The image service is `serverless/modal_moderation.py`: CPU only, scale-to-zero, bearer
token, images sent as base64 bytes and never as URLs (it fetches nothing on anyone's
behalf). Cold start 13 s, about 2 s a check warm including the upload; 270 ms of that is
the models on a laptop CPU. The decision from the scores is `serverless/moderation_policy.py`,
unit-tested in CI.

Every decision is logged to `moderation_events` with the classifier, its version and the
scores. Refusals and flags are listed for the founder at `/admin/moderation`
(`ADMIN_EMAILS`), where reports are recorded and resolved (10.5).

## The models

| Check | Model (revision) | Licence | Measured |
|---|---|---|---|
| NSFW | `Falconsai/nsfw_image_detection` (`96cb0d03`) | Apache-2.0 | Highest score on the site's 202 approved stills: **0.0245**. Card: 98.0% accuracy. |
| Faces | OpenCV YuNet 2023mar (`3cc26e7f`) | MIT | 36 faces found in 202 stills; 14 ms with the age check |
| Apparent age | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (`1a25a446`), zero-shot child / teenager / adult | MIT | Fictional adults on the site scored up to **0.894 child** and **0.994 teenager** |
| Prompts | Word rules | ours | **0 of 191** of the site's prompts refused; every probe refused |

## The policy, and why

- **NSFW blocks at 0.5**, against a measured worst case of 0.0245 on clean images.
- **A young-looking face does not block by itself.** Zero-shot CLIP cannot tell a teenager
  from a young adult, or reliably a child from an adult: blocking on it would refuse
  ordinary selfies. A face above 0.5 "child" instead lowers the NSFW line to **0.2** and
  marks the image for review. That targets the harm the check exists for, sexualised
  minors, without refusing families or young adults. **This interprets the founder's
  "minor checks" (decision 10); confirm or change it before launch.**
- **Prompts use rules, not a classifier.** Sexual terms are refused outright (the site is
  SFW); a minor term beside a sexualising one is refused with its own reason; a list of real,
  named public figures is refused (a starting list; the acceptable-use terms ban every real
  person's likeness without consent). What a rule misses, the frame check catches before
  delivery.
- **Uploads** are re-encoded as PNG with EXIF rotation applied and all metadata dropped, capped
  at 2048 px; an image identical (SHA-256) to one refused before is refused on sight; refused
  images are deleted at once.

## Considered and rejected

| Model | Why not |
|---|---|
| `KoalaAI/Text-Moderation` (OpenRAIL) | Could not separate the site's prompts from explicit ones: "fictional friends sharing pizza" scored 0.65 sexual, above "a nude woman lying on a bed" at 0.49, and "pornographic image of a couple" scored 0.001. |
| `openai/clip-vit-base-patch32` | Its model card puts any deployed use out of scope. |
| `nateraw/vit-age-classifier` | No licence: not usable commercially. |
| `Civitai/age-vit` (Apache-2.0) | Fine-tuned from the unlicensed model above; its licence claim does not stand. |
| `michellejieli/NSFW_text_classifier` | Not retrievable from the Hub. |

## Known limits

- Age is the weakest check; review flags are the backstop, not a guarantee.
- Word rules miss paraphrase and other languages; the frame check is the backstop.
- The real-people list is short by design. Reports and takedowns (`/admin/moderation`) are
  the backstop, and `ABUSE_EMAIL` must be set before video is rolled out to everyone.
- If rules prove insufficient, `ibm-granite/granite-guardian` (Apache-2.0) is the next
  candidate for prompts; it was not measured here.
