<a id="readme-top"></a>

<p align="center">
  <img src="public/fastdiff-logo.svg" alt="fastdiff" width="350" height=auto />
</p>

<div align="center">
  <p>Benchmarking the p95 latency, VRAM, and quality tradeoff of quantised SDXL — served as TensorRT engines on GPU.</p>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=ffffff" alt="Python" /></a>
  <a href="https://developer.nvidia.com/tensorrt">
    <img src="https://img.shields.io/badge/TensorRT-10.3-76B900?style=flat-square&logo=nvidia&logoColor=ffffff" alt="TensorRT" /></a>
  <a href="https://nextjs.org/">
    <img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=ffffff" alt="Next.js" /></a>
  <a href="https://github.com/aqilmarwan/fastdiff/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/aqilmarwan/fastdiff?style=flat-square" alt="license" /></a>
  <a href="">
    <img src="https://img.shields.io/github/last-commit/aqilmarwan/fastdiff?style=flat-square" alt="last update" /></a>
  <h4>
    <a href="https://fastdiff.vercel.app">Live demo</a>
  </h4>
</div>


> [!NOTE]
> The **demo plane** runs the entire studio on CPU with **zero GPUs** — `docker compose up` and go. GPUs are only needed to build engines and to serve/benchmark the real (TensorRT) plane...
> Huge migration has been done after few iterations of this project. Since AWS is new in ap-southeast-5, P and G GPU instances required for serving p95/p98 is limited.

> [!WARNING]
> **Status:** the **FP16** variants are validated end-to-end (build → serve → correct image → benchmark). **INT8** (entropy calibration) and **FP8** (ModelOpt Q/DQ) are in progress and currently build as FP16 fallbacks, so their latency numbers aren't yet distinct. The demo plane is what CI exercises.



# Table of contents

[Overview](#overview)

[How it works](#how-it-works)

- [Two planes](#two-planes)
- [Serving](#serving)
- [Build pipeline](#build-pipeline)
- [Infrastructure](#infrastructure)

[Variants](#variants)

[Running locally](#running-locally)

- [Requirements](#requirements)
- [Demo plane](#demo-plane)
- [Tests](#tests)

[Building engines](#building-engines)

[Deploying to Modal](#deploying-to-modal)

[Benchmarking](#benchmarking)

[Repository layout](#repository-layout)

[License](#license)

[Authors](#authors)

[Credits](#credits)

[back to top](#readme-top)

---



## Overview

**fastdiff** exists to answer one question with real numbers: *what does quantising
SDXL actually cost you, and what does it buy?* It serves the same SDXL 1.0 model as
a matrix of **precision × style** TensorRT engines — FP16, INT8, FP8, each as Base
or LoRA — and measures the tradeoff for each on **consistent, dedicated GPU
hardware**: p50/p95/p99 latency, peak VRAM, and quality.

Latency is the deliverable, so two things matter:

- **The engines are prebuilt TensorRT** `.plan` **files.** There is no Hugging Face or
`diffusers` at serving time — the text encoders, UNet, and VAE run as engines and
the scheduler is vendored. That strips framework overhead out of the measurement.
- **It runs on a warm, pinned L40S (Modal serverless,** `min_containers=1`**).** One
dedicated, always-warm card gives reproducible p95 instead of cold-start and
run-to-run allocation variance.

A web studio (studio + compare pages) streams generations over SSE and renders the
metrics side by side; `serverless/bench_compare.py` produces the percentile tables,
and `serverless/bench_aiperf.py` corroborates them with NVIDIA AIPerf - an outside
load generator that knows nothing about this project.

[back to top](#readme-top)

---



## How it works

The system is three stages — **build** engines offline, **serve** them on a warm
L40S (Modal serverless), and **benchmark**:

```mermaid
flowchart TB
    subgraph build["Build pipeline — offline, GPU box / EC2, orchestrated by build_flow.py"]
        direction TB
        hf["SDXL 1.0 weights (Hugging Face)"]
        lora["LoRA .safetensors<br/>(trained or fetched)"]
        fuseLora["fuse LoRA into UNet<br/>(fuse_lora)"]
        onnx["export ONNX<br/>text_encoder x2 · unet · vae_decoder"]
        trt["build TensorRT engines<br/>fp16 · int8 (calibrated) · fp8"]
        bundle["bundle: .plan x4 + tokenizers + metadata"]
        s3[("S3<br/>engine bundles")]

        hf --> fuseLora
        lora -. optional .-> fuseLora
        fuseLora --> onnx --> trt --> bundle --> s3
    end

    subgraph serve["Serve — Modal serverless, warm L40S (min_containers=1)"]
        direction TB
        sync["sync_engines: S3 → Modal Volume<br/>(once per engine)"]
        deploy["modal deploy → ASGI endpoint"]
        pod["warm container<br/>FastAPI + TensorRTBackend"]

        sync --> pod
        deploy --> pod
    end

    subgraph clients["Clients"]
        direction TB
        web["Web studio (Vercel)"]
        bench["serverless/bench_compare.py"]
        aiperf["NVIDIA AIPerf<br/>serverless/bench_aiperf.py"]
    end

    s3 --> sync
    web -->|"POST /generate (SSE)"| pod
    bench -->|"N requests @ conc=1"| pod
    pod -->|"p50 / p95 / p99 + $/gen"| bench
    aiperf -->|"POST /v1/images/generations"| pod
    pod -->|"independent latency distribution"| aiperf
```





### Two planes

The service picks its backend at startup, so the exact same product runs with or
without a GPU:


| Plane    | When                        | Backend                                       | GPU  |
| -------- | --------------------------- | --------------------------------------------- | ---- |
| **demo** | no CUDA, or `STUDIO_DEMO=1` | seeded procedural renderer, simulated metrics | none |
| **real** | CUDA + TensorRT present     | prebuilt TRT engines, measured metrics        | yes  |


The demo plane makes the whole frontend exercisable in local dev and CI; its
metrics are derived from the registry and clearly logged as simulated. The backend
is chosen once at startup:

```mermaid
stateDiagram-v2
    [*] --> Startup
    Startup --> Demo: STUDIO_DEMO=1<br/>or no CUDA<br/>or no TensorRT
    Startup --> TensorRT: CUDA + TensorRT present
    Demo: DemoBackend<br/>(procedural image, simulated metrics)
    TensorRT: TensorRTBackend<br/>(prebuilt engines, measured metrics)
    Demo --> [*]
    TensorRT --> [*]
```





### Serving

`inference/` is a FastAPI service exposing five endpoints :- 

- `GET /variants`
- `POST /generate` (SSE)
- `GET /healthz`
- `POST /v1/images/generations` - the OpenAI Images shape, non-streaming. Same
  backend, same engines; it exists so a standard harness (NVIDIA AIPerf, or any
  OpenAI client) can drive the service without speaking fastdiff's SSE contract.
  The variant is chosen with the OpenAI `model` field, and the server-measured
  metrics ride back in a `fastdiff` block alongside the image.
- `GET /gpu/metrics` - GPU telemetry (power, utilization, VRAM, temperature) in
  DCGM exposition format, read from NVML. Serverless platforms do not expose a
  DCGM exporter for your container, so the container publishes its own and AIPerf
  scrapes it. 503s where there is no GPU, rather than reporting zeros.

Generations are serialized process-wide by a single lock. The TensorRT execution
context is single-threaded and the backend shares an engine LRU, so overlapping
generations would be a correctness problem and not just a noisy benchmark. That
lock is also what lets the Modal containers accept a second concurrent input: a
telemetry scrape is served while a generation is in flight, without being able to
start a second one.

`TensorRTBackend` keeps an LRU set of  
engine bundles hot in VRAM (`max_resident`), runs the denoise loop, and measures  
cold-load / denoise / VAE latency, throughput, and peak VRAM around the real work.  
Engine bundles are synced once from S3 into the Modal Volume the warm container  
mounts — nothing is downloaded from Hugging Face at request time. A single  
`POST /generate` on the real plane flows like this:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (web / bench_compare.py)
    participant API as FastAPI (main.py)
    participant B as TensorRTBackend
    participant E as TRT engines (VRAM)
    participant S as EulerScheduler

    C->>API: POST /generate {prompt, variantId, steps}
    API->>B: run(params, emit)
    B->>B: _ensure_loaded(variant) - LRU, cold-load .plan from /engines
    B-->>C: SSE status: load
    B->>E: text_encoder x2 (tokenized prompt + negative)
    E-->>B: prompt_embeds + pooled
    B-->>C: SSE status: denoise
    loop for each step
        B->>S: scale_model_input(latents)
        B->>E: unet(sample, t, embeds) - CFG, batch 2
        E-->>B: noise_pred
        B->>S: step() -> latents
        B-->>C: SSE progress {step, totalSteps}
    end
    B-->>C: SSE status: decode
    B->>E: vae_decoder(latents / scale)
    E-->>B: image tensor [-1, 1]
    B-->>C: SSE done {imageUrl (base64), metrics}
```





### Build pipeline

`pipelines/` turns the base checkpoint into the servable engines. This is offline
and **not** latency-critical, so it can run anywhere with a GPU:

```mermaid
flowchart LR
    hf["HF weights<br/>(once)"] --> onnx["ONNX export<br/>build_engines.py"]
    onnx --> trt["TensorRT engine<br/>fp16 / int8 / fp8"]
    trt --> s3[("publish to S3")]
    s3 --> sync["Modal warm container<br/>mounts bundles from Volume"]
```



`build_flow.py` (Metaflow + Ray) orchestrates train-LoRA → build → benchmark on any
CUDA GPU. Only the UNet is quantised; the VAE (fp16-fix) and text encoders stay FP16.

### Infrastructure

Serving runs on **Modal serverless**: a warm L40S container (`min_containers=1`)
mounts the engine bundles from a Modal Volume (synced once from S3) and serves the
FastAPI app as an HTTPS ASGI endpoint. One dedicated, pinned card = reproducible
latency, with no cluster, GPU quota, or image registry to manage. The web app is
hosted separately on Vercel. `serverless/runpod_handler.py` is an equivalent RunPod
deployment reading the same engines from S3.

[back to top](#readme-top)

---



## Variants

The precision × style matrix served by `GET /variants`. Numbers are the target
tradeoff on a single L40S (the build flow measures and syncs them into
`inference/variants.yaml`):


| Variant     | Precision | Style | Size    | Peak VRAM | Throughput | Quality | Status             |
| ----------- | --------- | ----- | ------- | --------- | ---------- | ------- | ------------------ |
| FP16 · Base | FP16      | Base  | 13.0 GB | 18.4 GB   | 7.8 it/s   | 98      | ✅ validated        |
| FP16 · LoRA | FP16      | LoRA  | 13.2 GB | 18.7 GB   | 7.6 it/s   | 97      | ✅ validated        |
| INT8 · Base | INT8      | Base  | 7.1 GB  | 11.2 GB   | 12.6 it/s  | 95      | 🚧 calibration WIP |
| FP8 · Base  | FP8       | Base  | 6.6 GB  | 9.6 GB    | 16.4 it/s  | 92      | 🚧 needs ModelOpt  |
| FP8 · LoRA  | FP8       | LoRA  | 6.8 GB  | 9.9 GB    | 15.8 it/s  | 90      | 🚧 needs ModelOpt  |


> [!NOTE]
> Only the UNet is quantised; the VAE and text encoders stay FP16. `quality` is a
> CLIP image-text score normalised against FP16 — i.e. *fidelity retained vs FP16*.

[back to top](#readme-top)

---



## Running locally



### Requirements

- Docker (for the one-command demo), or Python 3.11 + Node 20 / pnpm for dev.
- **No GPU and no model downloads** are needed for anything in this section.



### Demo plane

The fastest path — inference (demo) + web, on CPU:

```bash
docker compose -f docker/docker-compose.yml up --build
# open http://localhost:3000
```

Or run the two services directly:

```bash
# inference (demo plane)
cd inference && pip install -r requirements.txt
STUDIO_DEMO=1 uvicorn main:app --port 8000

# web
cd web && pnpm install && pnpm dev   # http://localhost:3000
```

If the API is unreachable, the studio transparently falls back to in-browser demo
data, so the frontend is always usable.

### Tests

```bash
cd inference && STUDIO_DEMO=1 pytest -q     # API + smoke tests (demo plane)
cd web && pnpm lint && pnpm build           # lint + typecheck + build
```

[back to top](#readme-top)

---



## Building engines

Build the engines once on any L40S GPU box, publish to S3, then point the serving
plane at the bucket (Modal syncs them into its Volume). Building isn't
latency-sensitive, but the `.plan` files are device-specific — build on the same
GPU class you serve on (L40S):

```bash
pip install -r pipelines/requirements.txt -r inference/requirements.txt -r inference/requirements-gpu.txt

# build every variant, publish .plan bundles to S3, sync measured metrics back
python pipelines/build_flow.py run --sync --engine-s3 s3://<bucket>
```

**LoRA** is fused into the engine at build time, so a pre-trained SDXL LoRA works
with no dataset — `./pipelines/fetch_lora.sh` grabs one, then build with `--skip-train`.
To train your own, add instance images under `pipelines/data/<name>/` (see
`pipelines/data/README.md`) and drop `--skip-train`.

> The build-time TensorRT version **must match** the serving runtime (both 10.3),
> since `.plan` engines aren't portable across major versions.

[back to top](#readme-top)

---



## Deploying to Modal

Serving runs on **Modal serverless** on an **L40S**, kept warm (`min_containers=1`)
for a stable p95. Modal supplies the GPU and a persistent Volume for the engines;
the FastAPI app from `inference/main.py` is served verbatim as a Modal ASGI
endpoint (`serverless/modal_app.py`). No cluster, no quota, no image registry.

```bash
# 1. one-time: store a read-only S3 key so Modal can pull the engines
modal secret create aws-s3-readonly \
  AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_DEFAULT_REGION=ap-southeast-5

# 2. one-time per engine: sync the .plan bundle from S3 into the Modal Volume
modal run serverless/modal_app.py::sync_engines --engine fp16-base

# 3. deploy the warm endpoint (prints the https URL)
modal deploy serverless/modal_app.py
```

> [!NOTE]
> The engines are TensorRT `.plan` files built for the **L40S**, so serving pins
> L40S (or L40 — same Ada arch). A different GPU class runs a slow, wrong-device
> fallback. `serverless/runpod_handler.py` is an equivalent RunPod deployment that
> pulls the same engines from S3.

[back to top](#readme-top)

---



## Benchmarking

The whole point — `serverless/bench_compare.py` fires N generations against the
warm endpoint and reports p50/p95/p99 of the end-to-end wall time and the
server-measured denoise time (network-independent), plus a derived $/generation:

```bash
URL=https://<your-app>.modal.run
python3 -u serverless/bench_compare.py --url $URL --label modal \
  --variant fp16-base --n 20 --steps 30 --gpu L40S --price-per-hour 1.95
```



### NVIDIA AIPerf

Self-reported numbers from a project's own benchmark client are worth what you
paid for them. [**AIPerf**](https://github.com/ai-dynamo/aiperf) - NVIDIA's
generative-AI load generator, part of [Dynamo](https://github.com/ai-dynamo) and
the successor to `genai-perf` - is the independent second opinion: an outside
tool, driving the same warm GPU through the OpenAI-compatible endpoint, with no
knowledge of fastdiff at all.

`serverless/bench_aiperf.py` wraps it: it writes the prompt file, invokes
`aiperf profile` with the flags the endpoint needs, and reports the percentile +
cost table in the same shape `bench_compare.py` prints.

```bash
pip install -r serverless/requirements-bench.txt

python3 serverless/bench_aiperf.py --url $URL --label modal \
  --variant fp16-base --n 20 --steps 30 --gpu L40S --price-per-hour 1.95
```

```
===== modal :: aiperf :: fp16-base @ 30 steps, 1024x1024, N=20, conc=1 =====
metric                       p50       p95       p99      mean       min       max
----------------------------------------------------------------------------------
request latency (s)         ...       ...       ...       ...       ...       ...
throughput (img/s)          ...
```

The two clients answer different questions, so run both:

| | `bench_compare.py` | `bench_aiperf.py` |
| --- | --- | --- |
| endpoint | `POST /generate` (SSE) | `POST /v1/images/generations` |
| measures | wall time **and** the server-side cold-load / denoise / VAE split | client-observed request latency only |
| concurrency | 1, by design | any (`--concurrency`) |
| dependencies | stdlib only | `aiperf` |
| answers | *where does the time go inside the container?* | *what does an outside load generator see?* |

#### GPU telemetry

AIPerf reads power, utilization, VRAM, and temperature by scraping a DCGM
exporter, and its default is to probe `localhost:9400`. That finds nothing when
the GPU is in someone else's cloud, which is why an out-of-the-box run reports
*"No GPU telemetry data collected"*.

Modal does not expose a DCGM exporter for your container, and no amount of
configuration on their side is coming. It does give you NVML inside the
container, so the service publishes the same format itself at `GET /gpu/metrics`
(`inference/gpu_metrics.py`) and the bare flag points AIPerf back at the endpoint
it is already benchmarking:

```bash
python3 serverless/bench_aiperf.py --url $URL --gpu-telemetry
```

```
----- GPU telemetry (scraped from the serving container) -----
  gpu 0 :: NVIDIA L40S
    GPU utilization    avg     76.0 %   (peak 99.0 %)
    power draw         avg    276.7 W   (peak 346.9 W)
    memory used        avg     15.5 GB   (peak 19.2 GB)
    temperature        avg     68.6 C   (peak 79.5 C)
```

Only the fields AIPerf's parser actually maps are emitted. `DCGM_FI_PROF_SM_ACTIVE`
and `DCGM_FI_DEV_XID_ERRORS` have no NVML equivalent and are left out rather than
faked, so a missing metric reads as missing instead of as a confident zero. Pass an
explicit URL (`--gpu-telemetry http://host:9400/metrics`) to use a real DCGM
exporter instead.

Anything the wrapper does not model is forwarded to `aiperf` verbatim after `--`:

```bash
python3 serverless/bench_aiperf.py --url $URL --concurrency 4 \
  -- --header 'Authorization: Bearer sk-...' --benchmark-duration 120
```

> [!NOTE]
> On the real plane the TensorRT execution context is single-threaded, so
> `--concurrency > 1` **queues** on the GPU rather than overlapping on it. That is
> still a real number - it is what a burst of users experiences - but read it as
> queueing behaviour, not parallel throughput.

> [!WARNING]
> Known upstream flake in `aiperf` 0.12.0 (seen on macOS): roughly half of runs
> complete every HTTP request and then stall inside AIPerf's own record pipeline
> (`0 of N records processed` → `Dataset configuration not received after
> 300.0s`). It reproduces against a trivial mock server, so it is not about this
> service. The wrapper kills a stalled attempt - the whole process group, since
> AIPerf forks a fleet of child services - and retries; tune with `--timeout` and
> `--retries`.



### Modal vs RunPod - L40S, fp16-base, 30 steps, N=20, warm, concurrency 1

<p align="center">
  <img src="public/serverless-benchmark.png" alt="Modal vs RunPod L40S serverless benchmark" width="100%" />
</p>


| metric                                  | Modal (serverless) | RunPod (Pod)          |
| --------------------------------------- | ------------------ | --------------------- |
| GPU latency (server-measured) p50 / p95 | 2.74s / 2.75s      | 2.71s / 2.75s         |
| denoise p50                             | 2.64s              | 2.62s                 |
| throughput (mean)                       | 11.4 steps/s       | 11.5 steps/s          |
| wall p50 / p95                          | 6.9s / 10.7s       | 4.1s / 4.7s           |
| cost / 1000 images (p50)                | $3.75              | **$0.90**             |
| keep-warm / day                         | $46.80 @ $1.95/hr  | **$18.96** @ $0.79/hr |


<p align="center">
  <img src="public/flash-attention.png" alt="Vanila vs SDPA Pytorch Performance" width="100%" />
</p>

**Same GPU, same compute.** The server-measured denoise time is identical (~2.7s,
~11.4 steps/s) - as it must be, since both run the same L40S engine. The platforms
diverge on **cost** (RunPod ~76% cheaper at these rates) and **developer experience**
(Modal deployed in one command; RunPod took real operational effort to stand up).
Read the **server / denoise** rows for hardware-clean numbers - `wall` includes
network RTT and depends on region, so it is not a fair GPU comparison.

Reproduce both and regenerate the figure:

```bash
python3 serverless/bench_compare.py --url https://<modal-app>.modal.run \
  --label modal --gpu L40S --price-per-hour 1.95 --out serverless/modal.json
python3 serverless/bench_compare.py --url https://<pod-id>-8000.proxy.runpod.net \
  --label runpod --gpu L40S --price-per-hour 0.79 --out serverless/runpod.json
python3 serverless/plot_bench.py --in serverless/modal.json serverless/runpod.json \
  --out public/serverless-benchmark.png
```

`scripts/generate.py` is a one-shot generate-and-save for a quick endpoint check.

[back to top](#readme-top)

---



## License

Distributed under the MIT License. See [LICENSE](https://github.com/aqilmarwan/fastdiff/blob/main/LICENSE) for details.

## Authors

- **Aqil Marwan** — [@aqilmarwan](https://github.com/aqilmarwan)



## Credits

- [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — Stability AI
- [TensorRT](https://developer.nvidia.com/tensorrt) · [diffusers](https://github.com/huggingface/diffusers) · [FastAPI](https://fastapi.tiangolo.com/) · [Next.js](https://nextjs.org/)
- [AIPerf](https://github.com/ai-dynamo/aiperf) - NVIDIA Dynamo's generative-AI benchmarking tool
- [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) · Cyberpunk SDXL LoRA — [issaccyj/lora-sdxl-cyberpunk](https://huggingface.co/issaccyj/lora-sdxl-cyberpunk)

[back to top](#readme-top)
