/**
 * Set up the media bucket and its domain (docs/frontend-rebuild-prompt.md, 17.9).
 *
 *   pnpm media:r2-setup
 *
 * Idempotent: each step checks what is there and only changes what differs, so
 * it is safe to run again. Needs centshot.ai to be an active zone on the same
 * Cloudflare account (R2 serves a custom domain only from its own account's
 * zones) and CLOUDFLARE_API_TOKEN (scripts/media/r2.mts).
 *
 *   1. The bucket, `centshot-media`.
 *   2. Its CORS policy: GET and HEAD from any origin.
 *   3. media.centshot.ai attached to it, which makes it public there, behind
 *      Cloudflare's cache.
 *   4. A response header rule on media.centshot.ai that puts
 *      Access-Control-Allow-Origin on every response.
 *
 * Why any origin, and why the rule: everything in the bucket is public, and
 * read-only through the domain, so CORS guards nothing here. What it decides
 * is whether WebGL (components/media/Parallax.tsx) may read the pixels. R2
 * answers with CORS headers only when a request carries an Origin, and the
 * cache stores whichever answer came first. An <img> without crossorigin would
 * then cache a copy without the header, and the next texture load of that URL
 * would fail. Setting the header on every response at the edge, for every
 * origin, makes every copy the same: preview deployments and localhost
 * included.
 */

import { BUCKET, DOMAIN, ZONE, accountId, cloudflare } from "./r2.mjs";

const account = await accountId();
const r2 = `/accounts/${account}/r2/buckets`;

// 1. The bucket.
const buckets = await cloudflare<{ buckets: { name: string; location?: string }[] }>(`${r2}?name_contains=${BUCKET}`);
const existing = buckets.buckets.find((b) => b.name === BUCKET);
if (existing) {
  console.log(`bucket ${BUCKET}: exists (${existing.location ?? "location unknown"})`);
} else {
  const made = await cloudflare<{ name: string; location?: string }>(r2, { method: "POST", body: JSON.stringify({ name: BUCKET }) });
  console.log(`bucket ${BUCKET}: created (${made.location ?? "location unknown"})`);
}

// 2. CORS.
await cloudflare(`${r2}/${BUCKET}/cors`, {
  method: "PUT",
  body: JSON.stringify({
    rules: [
      {
        id: "public-read",
        allowed: { origins: ["*"], methods: ["GET", "HEAD"] },
        exposeHeaders: ["Content-Length", "Content-Range", "ETag"],
        maxAgeSeconds: 86_400,
      },
    ],
  }),
});
console.log("cors: GET and HEAD from any origin");

// 3. The domain.
const zones = await cloudflare<{ id: string; status: string; name_servers: string[] }[]>(`/zones?name=${ZONE}`);
const zone = zones[0];
if (!zone) throw new Error(`${ZONE} is not a zone on this account: add it in the Cloudflare dashboard first`);
if (zone.status !== "active") {
  throw new Error(`${ZONE} is ${zone.status}: point its nameservers at ${zone.name_servers.join(" and ")}, then run this again`);
}

type Domain = { domain: string; enabled: boolean; status: { ownership: string; ssl: string } };
const domains = async () => (await cloudflare<{ domains: Domain[] }>(`${r2}/${BUCKET}/domains/custom`)).domains;
if (!(await domains()).some((d) => d.domain === DOMAIN)) {
  await cloudflare(`${r2}/${BUCKET}/domains/custom`, {
    method: "POST",
    body: JSON.stringify({ domain: DOMAIN, zoneId: zone.id, enabled: true, minTLS: "1.2" }),
  });
  console.log(`domain ${DOMAIN}: attached`);
}
for (let attempt = 0; ; attempt += 1) {
  const domain = (await domains()).find((d) => d.domain === DOMAIN)!;
  if (domain.status.ownership === "active" && domain.status.ssl === "active") {
    console.log(`domain ${DOMAIN}: active, certificate issued`);
    break;
  }
  if (attempt === 60) throw new Error(`${DOMAIN} is still ${JSON.stringify(domain.status)} after 10 minutes; run this again later`);
  if (attempt === 0) console.log(`domain ${DOMAIN}: waiting for ${JSON.stringify(domain.status)} to become active`);
  await new Promise((resolve) => setTimeout(resolve, 10_000));
}

// 4. The header rule. The phase's entrypoint holds every rule of its kind on
// the zone, and PUT replaces them all, so this one is merged in by its ref.
type Rule = { ref?: string; description?: string; expression: string; action: string; action_parameters?: unknown; enabled?: boolean; version?: string; last_updated?: string };
const phase = `/zones/${zone.id}/rulesets/phases/http_response_headers_transform/entrypoint`;
const current = await cloudflare<{ rules?: Rule[] }>(phase).catch((error: Error) => {
  if (/10003|not found/i.test(error.message)) return { rules: [] };
  throw error;
});
const rule: Rule = {
  ref: "media_cors",
  description: `CORS on every ${DOMAIN} response, cached or not (scripts/media/r2-setup.mts)`,
  expression: `(http.host eq "${DOMAIN}")`,
  action: "rewrite",
  action_parameters: {
    headers: {
      "Access-Control-Allow-Origin": { operation: "set", value: "*" },
      // So the site can time media loads (Resource Timing) across origins.
      "Timing-Allow-Origin": { operation: "set", value: "*" },
    },
  },
  enabled: true,
};
const others = (current.rules ?? []).filter((r) => r.ref !== rule.ref);
const unstamped = (r: Rule): Rule => {
  const kept = { ...r };
  delete kept.version;
  delete kept.last_updated;
  return kept;
};
await cloudflare(phase, {
  method: "PUT",
  // Kept as they are, less what the server stamps on a rule itself.
  body: JSON.stringify({ rules: [...others.map(unstamped), rule] }),
});
console.log(`header rule: Access-Control-Allow-Origin on every ${DOMAIN} response`);
console.log(`\nReady: pnpm media:upload, then NEXT_PUBLIC_MEDIA_ORIGIN=https://${DOMAIN}`);
