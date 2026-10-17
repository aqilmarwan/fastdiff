# Pricing draft

**Status: draft for founder approval.** Nothing here ships until it is approved. Drafted 2026-10-13 from measured cost, as decided at the P1 gate. The values live in `web/lib/pricing/config.ts`, so approving a change is a one-file edit.

## What one image costs us

Measured on a warm L40S at 1024x1024: the median server-reported GPU time across the 2026-10-14 showcase render (149 images), on the SmoothQuant INT8 engine that replaced the one that lost prompts (`docs/int8-prompt-adherence.md`). That fix costs about 9% of INT8's speed. GPU time is the server-measured time the GPU is busy, not client wall time.

| Mode | Engine | GPU time | Capacity per GPU-hour |
|---|---|---|---|
| Draft | SDXL INT8, 20 steps | 1.33s | 2,717 images |
| Fast | SDXL INT8, 30 steps | 1.95s | 1,851 images |
| Max | SDXL FP16, 30 steps | 2.55s | 1,413 images |
| Sharp | FLUX.1-schnell BF16, 4 steps | 1.78s | 2,022 images |

A warm GPU costs money while idle, so **cost per image depends on utilisation** (the share of the day the GPU is actually generating): GPU rate × GPU time ÷ utilisation.

### Gross margin at the draft prices

| Host (L40S rate) | Mode | 100% busy | 70% | 40% | 20% |
|---|---|---|---|---|---|
| RunPod ($0.79/hr, $19/day warm) | Draft $0.0009 | +68% | +54% | +19% | -62% |
| | Fast $0.0014 | +70% | +56% | +24% | -52% |
| | Max $0.0019 | +71% | +58% | +26% | -47% |
| | Sharp $0.0019 | +79% | +71% | +49% | -3% |
| Modal ($1.95/hr, $47/day warm) | Draft $0.0009 | +20% | -14% | -99% | -299% |
| | Fast $0.0014 | +25% | -8% | -88% | -276% |
| | Max $0.0019 | +27% | -4% | -82% | -263% |
| | Sharp $0.0019 | +49% | +28% | -27% | -154% |

**The finding:** "cheapest per image" is a sustainable business on RunPod-class GPU pricing above roughly a third utilisation (Fast breaks even at 31%, Draft at 32%). On Modal it is not: Fast breaks even only at 75% utilisation. Launch traffic will start well below either figure, so early months run at a loss by design. That loss is the customer acquisition cost of the headline promise.

## Draft prices

### Per image (API pay-as-you-go, and what credits are spent at)

| Mode | Price | Cheapest comparable market price (2026-10-13) | Saving |
|---|---|---|---|
| Draft | **$0.0009** | Prodia SDXL, up to 25 steps: $0.0020 | 55% |
| Fast | **$0.0014** | Together SD XL: $0.00199 per 1024² image | 30% |
| Max | **$0.0019** | Together SD XL: $0.00199 per 1024² image | 5% |
| Sharp | **$0.0019** | FLUX.1-schnell on Replicate and fal: $0.003 per image | 37% |

Sharp (FLUX.1-schnell, square only for now) was approved at gate 1 on 2026-10-17 at Max's price; its GPU time is the warm L40S measurement from that session. It needs its own GPU (35 GB of VRAM), so a warm Sharp is a second $47/day on Modal: its margins above assume it shares nothing.

Max is only 5% under the cheapest market price. It is the premium tier and the anchor, and it still clears the "cheapest" bar, but only just.

### Creator plans (monthly; annual saves exactly 20%)

Plans buy credit with a bonus, so a plan always beats pay-as-you-go for someone who uses it.

| Plan | Price | Credit | Fast images | Effective Fast price | Queue | Annual |
|---|---|---|---|---|---|---|
| Starter | $8/mo | $9 | 6,429 | $0.00124 | Standard | $77/yr |
| Plus (recommended) | $20/mo | $25 | 17,857 | $0.00112 | Priority | $192/yr |
| Studio | $60/mo | $80 | 57,143 | $0.00105 | Top priority, 4 in parallel | $576/yr |

### API pay-as-you-go

Per-image prices as above. Prepaid balance, minimum top-up $5, optional auto top-up. Failed and moderation-blocked generations are refunded automatically. A prepaid balance is not optional: card networks cannot charge $0.0014 at a time.

### Free

| Grant | Size | Retail value | GPU cost (RunPod, 40% busy) |
|---|---|---|---|
| Anonymous, per visitor per day | 4 images (one batch) | $0.0056 | $0.004 |
| Signup bonus | 100 images | $0.14 | $0.10 |
| Referral, each side, after the friend's first image | 100 images | $0.14 | $0.10 |

## Not priced yet, and why

- **FLUX.1-schnell.** Its serving numbers are not benchmarked on the production path (`inference/flux.yaml` lists FP8 at 1.3 steps/s against BF16 at 2.5). Per `docs/fp8-when-it-pays.md`, FP8 is the *slower* build for FLUX.1. The comparable market price is Replicate at $0.003. Proposed: price it after a benchmark, and sell whichever build is faster, which contradicts the current "archive the BF16 reference" rule.
- **Qwen-Image.** Not built. Comparable: Together at $0.0058/MP (about $0.0061 per 1024² image).

## [ASK] To approve

1. **Hosting.** Does the "cheapest" promise commit us to RunPod-class pricing for serving? On Modal it loses money below 75% utilisation.
2. **Target margin.** The draft aims for about 60% gross margin at 70% utilisation. Is that the right target?
3. **The prices and plans above.**
4. **FLUX.1-schnell.** May the faster BF16 build be sold when FP8 is slower?
