# Operations Runbook - fastdiff inference (Modal serverless)

Operational commands for the **Modal serverless** plane. The project previously
ran on AWS EKS; that plane is **decommissioned** (teardown at the end). The only
AWS still in use is **S3** (the engine store) plus a read-only IAM user that Modal
and RunPod use to pull engines.

Video (staged launch, settings, the spend page, alerts, incidents) has its own
runbook: `docs/video-operations.md`.

## Facts

| Thing | Value |
|---|---|
| Modal app | `fastdiff-inference` (`serverless/modal_app.py`) |
| Endpoint | `https://mrwndevs--fastdiff-inference-inference-serve.modal.run` |
| GPU / warm | L40S, `min_containers=1` (always-warm) |
| Engines (on Modal) | Volume `fastdiff-engines` (one dir per engine) |
| Engine store (S3, **kept**) | `s3://quant-studio-engine-bucket` (ap-southeast-5) |
| S3 read secret | `aws-s3-readonly` (IAM user `fastdiff`, policy `fastdiff-engine-read`) |
| Benchmark | `serverless/bench_compare.py` -> `serverless/results/` |

Run everything from the repo root.

---

## 1. Deploy / update

```bash
modal deploy serverless/modal_app.py       # deploy/redeploy the warm endpoint
modal app list                             # apps + state
modal app stop fastdiff-inference          # stop (kills warm container = stops GPU cost)
```

Warm / scaling knobs live in `serverless/modal_app.py` (`@app.cls`):
`min_containers=1` (0 = scale to zero, cold starts) · `gpu="L40S"` ·
`scaledown_window=300`. Edit then `modal deploy`.

## 2. Engines (S3 -> Volume)

```bash
modal run serverless/modal_app.py::sync_engines --engine fp16-base
modal volume ls fastdiff-engines
modal volume ls fastdiff-engines /fp16-base
# other variants: --engine int8-base | fp8-base | fp16-lora | fp8-lora
```

## 3. Secrets

```bash
modal secret list
modal secret create aws-s3-readonly \
    AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_DEFAULT_REGION=ap-southeast-5
```

## 4. Logs / monitoring

```bash
modal app logs fastdiff-inference          # live logs (warm-up, requests, TRT)
modal container list                       # running containers (the warm L40S)
# dashboard: https://modal.com/apps/mrwndevs/main/deployed/fastdiff-inference
```

## 5. Test

```bash
URL=https://mrwndevs--fastdiff-inference-inference-serve.modal.run
curl -s $URL/healthz                       # {"status":"ok","plane":"tensorrt","variants":5}
curl -s $URL/variants | jq .
python3 scripts/generate.py $URL "a lighthouse at dusk" fp16-base   # writes out.png
```

## 6. Benchmark (warm p50/p95/p99 + cost)

Saves to `serverless/results/`:

```bash
URL=https://mrwndevs--fastdiff-inference-inference-serve.modal.run
python3 -u serverless/bench_compare.py --url $URL --label modal \
  --variant fp16-base --n 20 --steps 30 --gpu L40S --price-per-hour 1.95 \
  | tee serverless/results/modal-fp16-base.txt
```

### Baseline - fp16-base, 30 steps, 1024x1024, N=20, L40S, warm (2026-07-29)

| metric | p50 | p95 |
|---|---|---|
| wall total (incl. network) | 5.80 s | 6.34 s |
| **server total (GPU-busy)** | **2.59 s** | 2.62 s |
| &nbsp;&nbsp;- denoise | 2.49 s | 2.52 s |
| &nbsp;&nbsp;- vae decode | 0.10 s | 0.10 s |
| throughput | 12.0 steps/s | - |
| $ / generation | $0.0031 | $0.0034 |
| $ / 1000 gens | $3.14 | - |
| keep-warm idle | $1.95/hr = $46.80/day | - |

Full run output: `serverless/results/modal-fp16-base.txt`.

## 7. RunPod (alternative serverless - in progress)

Same engines, same benchmark. Handler + image: `serverless/runpod_handler.py`,
`serverless/Dockerfile.runpod`. Deploy notes are in the handler docstring; bench
with `--runpod-endpoint-id <id> --runpod-key <key>`. RunPod also pulls engines
from the same S3 bucket, so keep the S3 store + `fastdiff` user alive.

---

## 8. AWS decommission (one-time teardown)

The EKS serving plane is retired. **Keep** S3 + the read-only IAM user (Modal and
RunPod pull engines from them); **delete** everything else. Re-auth first:

```bash
aws login
export AWS_REGION=ap-southeast-5
aws sts get-caller-identity        # expect account 913488665670
```

**Keep (do NOT delete):**
- `s3://quant-studio-engine-bucket` - engine source of truth
- IAM user `fastdiff` + inline policy `fastdiff-engine-read` - Modal/RunPod S3 read
- Modal secret `aws-s3-readonly`

**Delete:**

```bash
# 1. EKS cluster (the expensive part; ~15 min). Removes Auto Mode nodes + the
#    Karpenter-managed instance profiles it created.
eksctl delete cluster --name quant-studio --region ap-southeast-5

# 2. ECR repo (inference images - unused; Modal/RunPod build their own)
aws ecr delete-repository --repository-name quantstudio-inference \
  --region ap-southeast-5 --force

# 3. IAM roles - detach inline policies, then delete. Helper:
del_role() {
  local r=$1
  for p in $(aws iam list-role-policies --role-name "$r" --query 'PolicyNames[]' --output text); do
    aws iam delete-role-policy --role-name "$r" --policy-name "$p"; done
  for a in $(aws iam list-attached-role-policies --role-name "$r" --query 'AttachedPolicies[].PolicyArn' --output text); do
    aws iam detach-role-policy --role-name "$r" --policy-arn "$a"; done
  aws iam delete-role --role-name "$r"
}
del_role ptq-gpu-github-deploy      # GitHub OIDC deploy role (CI deploy removed)
del_role ptq-gpu-inference-s3       # Pod Identity role (EKS pod S3 read)
del_role AmazonEKSAutoClusterRole   # Auto Mode cluster role (if eksctl left it)

# 4. (optional) GitHub OIDC provider - only the deleted deploy role used it
aws iam delete-open-id-connect-provider \
  --open-id-connect-provider-arn arn:aws:iam::913488665670:oidc-provider/token.actions.githubusercontent.com

# 5. Verify nothing GPU/cluster remains (S3 + fastdiff user should still list)
aws eks list-clusters --region ap-southeast-5
aws ecr describe-repositories --region ap-southeast-5 2>/dev/null
aws s3 ls | grep quant           # KEPT
aws iam list-user-policies --user-name fastdiff   # KEPT: fastdiff-engine-read
```

Already removed from the repo/GitHub during cleanup:
- `infra/` (all EKS/k8s/eksctl manifests + `infra/aws/*`)
- CI `build` + `deploy` jobs (`.github/workflows/ci.yml` is tests-only now)
- GitHub secret `AWS_DEPLOY_ROLE_ARN`, vars `AWS_REGION` / `ECR_REGISTRY` / `EKS_CLUSTER`
