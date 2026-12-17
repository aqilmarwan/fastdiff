# Brief 20261217-flux2-scale-to-zero

```
track:        engines
goal:         Redeploying FLUX.2 from main can no longer start an always-warm H200 for a model that is not on sale.
context:      Triage T5. serverless/modal_flux2_app.py on main: min_containers=1 on an H200 (about $96 a day).
              The deployed v2 (2026-10-27, 407f2ba*) shows Tasks 0. PR #58 changes this, but #58 is stalled on
              founder decisions. Pattern to copy: serverless/modal_flux_app.py and modal_app.py (min_containers=0,
              a CPU catalog endpoint so /variants never wakes the GPU, wake messaging via wakeSeconds).
done when:    - modal_flux2_app.py scales to zero with a CPU catalog, matching the other image apps
              - the change is identical to, or compatible with, what #58 does to the same file (no conflict
                that #58 would have to resolve differently); say which in the PR
              - its docstring and any comment that says "warm" are true
              - /verify-engines passes; nothing is deployed or run on Modal
out of scope: deploying (the founder deploys), FLUX.2 licensing or sale status, PR #58's other changes
ladder:       founder-PR
budget:       $0
```
