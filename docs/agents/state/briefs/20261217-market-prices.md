# Brief 20261217-market-prices

```
track:        web
goal:         The home page and every receipt show the sourced market comparison behind "cheapest" again, from prices re-read today.
context:      Triage T2 (docs/agents/state/triage.md). web/lib/pricing/market.ts (10 entries, all verifiedOn
              2026-10-13 or 2026-10-19, past MAX_AGE_DAYS = 30); web/lib/pricing/compare.ts hides a stale
              comparison by design; decision F2 and frontend-rebuild-prompt.md section 11.3 (substantiation);
              smoke check "hero claim is backed by a sourced comparison" (web/scripts/smoke.mjs).
done when:    - every entry's source opened today; price and billing updated to what the page says, verifiedOn
                set to the read date, or the entry removed if the page no longer offers the product
              - the PR lists each source, the figure read, and what changed (a table)
              - no rule in market.ts loosened (MAX_AGE_DAYS, the cheapest-reference rule, the ambiguity rule)
              - a test or check that fails 7 days before the oldest verifiedOn expires, so this is caught
                before the claim drops off again (triage can run it daily)
              - /verify-web passes; smoke against the preview passes "hero claim is backed by a sourced comparison"
              - screenshots of home "Same image, elsewhere" and one studio receipt, 1440 and 390 px
out of scope: our own prices (lib/pricing/config.ts), plan or credit changes, new competitors or models,
              the 30-day window itself
ladder:       founder-PR (comparative advertising claims)
budget:       $0
```
