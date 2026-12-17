# Brief 20261217-video-shot-list

```
track:        media
goal:         A video snippet shot list in the five creative lines, ready for the founder's gate 1, so rendering can start the day Cinema passes its gate.
context:      Triage T12; docs/status/media.md. web/scripts/media/video-shots.json (34 shots): V-A still uses the
              retired stage subjects (lighthouse, raincoat, salt flat, ramen) while the live stage is Napoleon,
              perfume, corgi, pocket city. video-launch-prompt.md section 12 (snippet rules, $100 cap, decision V16,
              V17); frontend-rebuild-prompt.md 18.1 and 18.14 (the five lines and their formulas) and 18.16.
              Engine facts to use: PR #58 Cinema T2V 1280x720 only, measured $0.0531 a clip (not yet billed).
done when:    - V-A, V-B, V-D and V-E redrafted into the five lines, every person fictional and said so in the
                prompt, icons inside the 18.1 guardrails
              - shots needing I2V, 9:16 or Quick are marked as waiting on those engines, not dropped
              - a gate 1 sheet for the video list, generated from video-shots.json (pnpm media:shot-list covers
                only the image list today, so extend it or add a sibling script), never hand-edited
              - a written cost estimate per batch against the $100 cap, from the measured per-clip cost, stated
                as an estimate
              - /verify-media passes; nothing rendered or uploaded
out of scope: any render, any upload or removal, the image shot list, site code
ladder:       founder-PR (gate 1 approval is the founder's)
budget:       $0
```
