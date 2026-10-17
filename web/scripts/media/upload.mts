/**
 * Upload the site's media to R2 (docs/frontend-rebuild-prompt.md, 17.9).
 *
 *   pnpm media:upload [--dry-run] [--verify-only] [--no-verify]
 *
 * Uploads every file lib/media/manifest.json lists, from public/ on the
 * machine that rendered it, to the same path in the bucket. Paths are
 * content-addressed (/m/<id>/<sha8>/...), so a key the bucket already holds at
 * the same size holds these bytes, and is skipped. Never deletes: taking files
 * down is media:remove, on purpose.
 *
 * Then checks every listed file through https://media.centshot.ai as a browser
 * fetches it -- with an Origin, so the WebGL path is exercised -- for its
 * status, size, type, cache lifetime and CORS header. Exits non-zero on any
 * miss, so the manifest is never published pointing at a file that is not
 * served. --no-verify skips that, for an upload before the domain is live;
 * run --verify-only once it is.
 */

import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { WEB } from "./encode.mjs";
import { CACHE_CONTROL, ORIGIN, bucket, contentType, keyOf, manifestFiles, pool } from "./r2.mjs";

const { values } = parseArgs({
  options: { "dry-run": { type: "boolean" }, "verify-only": { type: "boolean" }, "no-verify": { type: "boolean" } },
});
const files = manifestFiles();
const mb = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`;

if (!values["verify-only"]) {
  // Every file is on disk at the size the manifest recorded, or nothing is sent.
  const stale = files.filter((file) => {
    try {
      return statSync(join(WEB, "public", file.path)).size !== file.bytes;
    } catch {
      return true;
    }
  });
  if (stale.length) {
    throw new Error(`${stale.length} listed files are missing from public/ or differ from the manifest, e.g. ${stale[0].path}`);
  }

  const { client, url } = await bucket();
  const sent: number[] = [];
  let skipped = 0;
  await pool(files, 8, async (file) => {
    const key = keyOf(file.path);
    const head = await client.fetch(url(key), { method: "HEAD" });
    if (head.ok && Number(head.headers.get("content-length")) === file.bytes) {
      skipped += 1;
      return;
    }
    if (head.status !== 404 && !head.ok) throw new Error(`HEAD ${key}: ${head.status}`);
    if (values["dry-run"]) {
      console.log(`would upload ${key} (${file.bytes} bytes)`);
      sent.push(file.bytes);
      return;
    }
    const put = await client.fetch(url(key), {
      method: "PUT",
      body: readFileSync(join(WEB, "public", file.path)),
      headers: { "Content-Type": contentType(key), "Cache-Control": CACHE_CONTROL },
    });
    if (!put.ok) throw new Error(`PUT ${key}: ${put.status} ${await put.text()}`);
    sent.push(file.bytes);
    if (sent.length % 50 === 0) console.log(`  ${sent.length} uploaded...`);
  });
  const total = sent.reduce((sum, bytes) => sum + bytes, 0);
  console.log(`${values["dry-run"] ? "would upload" : "uploaded"} ${sent.length} files (${mb(total)}); ${skipped} already there`);
  if (values["dry-run"] || values["no-verify"]) process.exit(0);
}

// What a visitor gets, file by file.
const misses: string[] = [];
await pool(files, 16, async (file) => {
  const response = await fetch(`${ORIGIN}${file.path}`, { method: "HEAD", headers: { Origin: "https://centshot.ai" } });
  const problems = [
    response.status !== 200 && `status ${response.status}`,
    Number(response.headers.get("content-length")) !== file.bytes && `size ${response.headers.get("content-length")} not ${file.bytes}`,
    response.headers.get("content-type") !== contentType(file.path) && `type ${response.headers.get("content-type")}`,
    response.headers.get("cache-control") !== CACHE_CONTROL && `cache-control ${response.headers.get("cache-control")}`,
    response.headers.get("access-control-allow-origin") !== "*" && `no CORS header`,
  ].filter(Boolean);
  if (problems.length) misses.push(`${file.path}: ${problems.join(", ")}`);
});
if (misses.length) {
  console.error(misses.slice(0, 20).join("\n"));
  throw new Error(`${misses.length} of ${files.length} files are not served right from ${ORIGIN}`);
}
console.log(`verified: all ${files.length} files served from ${ORIGIN} with the right size, type, cache lifetime and CORS`);
