# Serving a video mode: the contract with the web app

For the engine track. A video serving app (one per mode: Quick, Cinema) is
plugged into the site by listing it in `VIDEO_BACKENDS` (`cinema=https://...`).
Everything else -- pricing, credit, refunds, storage, polling, the studio, the
API -- is already built and running against a stand-in backend
(`web/lib/video/demo-backend.ts`). This page is what the real one must do.

The web side of the contract is `web/lib/video/backend.ts`; the GPU side's
delivery is `inference/video_delivery.py`, tested on CPU, which a serving app
calls once its frames are rendered.

## The HTTP surface

Both requests carry `Authorization: Bearer <VIDEO_BACKEND_TOKEN>`; refuse
anything else.

### `POST /submit`

Body: a `VideoSubmission` (JSON, camelCase):

| Field | Meaning |
|---|---|
| `jobId` | The web app's id for the clip. |
| `variantId` | The engine to run, e.g. `wan22-a14b-t2v-lightning`. |
| `task` | `t2v` or `i2v`. |
| `prompt` | What ran: a camera preset's sentence already prepended. The web app caps it at 2,000 characters, a coarse bound only: it is not the engine's limit (below). |
| `seed`, `steps` | As given. |
| `width`, `height`, `frames`, `fps` | The mode's native size and length (e.g. 1280 x 720, 81 at 16). |
| `startImageUrl` | `i2v` only: a signed GET of the start frame, already cropped and sized to `width` x `height`. |
| `outputs.clip`, `outputs.poster` | Presigned PUTs for the MP4 (`video/mp4`) and the poster (`image/webp`). The content type is signed: send exactly that. |
| `callbackUrl` | Where the outcome goes, signed. |
| `provenance` | `{ generator, model, mode, createdAt }`: the words stamped on the file. |

Return at once with `{ "callId": "<your id>" }` (2xx) and render on the GPU's
own time (Modal: `spawn`). Never hold the request open for the render.

### Prompt length: refuse, never truncate

The binding limit is the **engine's optimisation profile**: the build-time max on
each dynamic text axis (valid text positions). A prompt over it cannot run, and
a prompt cut to fit it would be billed for words the model never read. So:

- **Count with the model's own tokenizer, at `/submit`, before spawning.**
  Characters are no proxy: English runs about 4 characters a token, CJK about 1,
  so 2,000 Chinese characters is roughly 4x over a 512-position profile.
- **Each stream against its own max.** Streams budget different things: on
  HunyuanVideo 1.5, Qwen2.5-VL's positions cover the whole prompt (1,000 padded,
  17-20 valid in calibration), while ByT5's 256 cover only quoted text to be
  rendered as lettering (none valid for a prompt without any).
- **Over any max: refuse** with HTTP 422 and
  `{ "error": { "code": "prompt_too_long", "message": "<stream>: <n> of <max>" } }`
  (`video_delivery.refusal(...)`). The web app shows "The prompt is too long for
  <mode>. Shorten it and try again." and refunds; the message is logged.
- **If one slips through** (the encoder's mask shows truncation at render time),
  fail instead of rendering: `courier.fail(submission, call_id, metrics, detail,
  code=PROMPT_TOO_LONG)` calls back `failed` with `errorCode: "prompt_too_long"`,
  which the web app words and refunds the same way.
- **The catalog entry carries each stream's max**, labelled by what it budgets,
  so the web app can warn before submit. Models do not share one shape of
  limit, so the field is a list:

  ```json
  "textBudgets": [
    { "stream": "qwen2.5-vl", "covers": "prompt",    "maxPositions": 1000, "kind": "profile" },
    { "stream": "byt5",       "covers": "lettering", "maxPositions": 256,  "kind": "profile" }
  ]
  ```

  `covers` is `prompt` (the whole prompt) or `lettering` (only quoted text to
  be rendered as glyphs). `kind` is `profile` (the engine's build-time max on a
  dynamic axis, set to the encoder's own ceiling, since a profile below what
  serving can send fails on the first call, not at build) or `fixed` (the
  architecture's own length). Both are refused the same way at submit; `kind`
  says who can move the number. A `profile` limit can be raised by rebuilding
  the engine, up to the encoder's ceiling; a `fixed` one cannot be raised by any
  rebuild, so a request for longer prompts on that model is a model change, not
  an engine change. The fields are the catalog's own (inference/schemas.py,
  camelCase by its alias generator), beside `sizes`, from the same bundle
  metadata. Measured by the engine track, 2026-10-20:

  | Model | Stream | Covers | Max | Kind | Valid in calibration |
  |---|---|---|---|---|---|
  | Wan 2.2 T2V | umT5 | prompt | 512 | fixed (unmasked cross-attention) | 15-16 for a real prompt, 1 unconditional |
  | HunyuanVideo 1.5 T2V 720p | Qwen2.5-VL | prompt | 1000 | profile | 17-20 |
  | HunyuanVideo 1.5 T2V 720p | ByT5 | lettering | 256 | profile | 0 without lettering |

  Wan's 512 is a hard limit: its tokenizer would cut a longer prompt, so the
  submit check refuses it the same way.

Any other failure code is treated as ours: the creator reads only that the clip
could not be made.

### `GET /calls/{callId}`

For a clip whose callback never came. Answer `{ "state": "running" }`,
`{ "state": "finished" }`, `{ "state": "failed", "error": "..." }`, or 404 for an
id you have never seen. The web app settles and refunds a clip that is past
its deadline (the mode's wake time twice, its render three times, plus five
minutes) unless you say it is still running.

## Delivering a clip

When the frames are rendered, encode the MP4 (H.264, yuv420p, `+faststart`)
and hand it over:

```python
from video_delivery import Delivery, Metrics, Submission

courier = Delivery.from_env()           # once per container
submission = Submission.from_json(body)  # the /submit body
courier.deliver(submission, Path("render.mp4"), Metrics(cold, cold_start_s, gpu_s, render_s), call_id)
```

`deliver` does, in order, and calls back exactly once:

1. **Output check**: eight frames from first to last go to the moderation
   service's `/frames`; the worst frame decides. Blocked: nothing is uploaded
   and the callback says `withheld`. If the check cannot run, the clip fails
   rather than ship unchecked.
2. **Provenance**: "AI-generated by <generator> (<model>, <mode> mode)" in the
   MP4's metadata, then C2PA content credentials (`c2pa.created`, IPTC
   `trainedAlgorithmicMedia`), signed last.
3. **Upload**: the clip and a WebP of its first frame, to the presigned URLs.
4. **Callback**: `{ jobId, callId, outcome, metrics, moderation | error }`,
   signed `x-signature: t=<unix>,v1=<hex HMAC-SHA256("<t>.<body>")>`, retried
   with backoff on a 5xx. The web app records a clip as made only once both
   files are in storage, so upload before calling back (`deliver` does).

`metrics`: `cold` (this container started for this clip), `coldStartSeconds`
(spawn to model ready, when cold), `gpuSeconds` (all GPU time this clip held,
what the spend breaker meters), `renderSeconds` (denoise and decode).

A failure anywhere after the render is reported as `failed` with a reason; the
web app logs the reason, refunds the creator and tells them only that it
failed. A render that crashes before `deliver` should still call back
`failed` (`courier.call_back(...)`), or the clip waits for its deadline.

## Secrets (Modal)

| Secret | Holds | Shared with |
|---|---|---|
| `video-backend` | `VIDEO_BACKEND_TOKEN` | the web app (`VIDEO_BACKEND_TOKEN`) |
| `video-callback` | `VIDEO_CALLBACK_SECRET` | the web app (`VIDEO_CALLBACK_SECRET`) |
| `moderation-token` | `MODERATION_URL`, `MODERATION_TOKEN` | the moderation app |
| `c2pa-signing` | `C2PA_SIGNING_CHAIN`, `C2PA_SIGNING_KEY` | nobody |

Make the C2PA chain with `python inference/c2pa_cert.py --org <brand> --out
./c2pa` (instructions in the file). It is our own certificate, not on the C2PA
trust list: readers verify the credentials and show the signer as untrusted,
which is decision 25's "unsigned at launch". A purchased certificate goes in
the same secret later.

The image needs ffmpeg and `inference/requirements-video.txt`.
