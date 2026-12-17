# Brief 20261217-serving-docs

```
track:        serving
goal:         Someone deploying or debugging serving from README.md and docs/RUNBOOK.md gets the system that exists, not the one from July.
context:      Triage T9; drift lists in docs/status/serving.md and docs/status/engines.md (PR #63). Main items:
              always-warm L40S (now scale to zero, 600 s idle); the variant table's old metrics (variants.yaml has
              the measured ones); one app and one endpoint (now SDXL, FLUX, FLUX.2, moderation and video apps, and
              the generate|catalog URL pairs the web app needs); a missing .github/workflows/ci.yml; serverless/
              plot_bench.py, deleted; inference/main.py and serverless/modal_app.py docstrings ("exactly the two
              endpoints", "Kubernetes", min_containers=1).
done when:    - every serving and engines drift item in the two status files is fixed in the doc or docstring
                it names, or listed in the PR as deliberately left (with why)
              - numbers are copied from variants.yaml or the measured docs, never retyped from memory
              - docs/status/serving.md drift section rewritten to what is left
              - /verify-serving passes (docstring edits are code)
out of scope: behaviour changes, endpoint names, the master prompts (a separate brief), web/README.md (web track)
ladder:       founder-PR
budget:       $0
```
