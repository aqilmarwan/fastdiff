/**
 * Take files down from the media bucket (docs/frontend-rebuild-prompt.md, 17.9):
 * the one way anything leaves it, kept apart from media:upload on purpose.
 *
 *   pnpm media:remove                  # list what the manifest no longer lists
 *   pnpm media:remove --yes            # ...and delete exactly those
 *   pnpm media:remove --yes m/a1/3f2c1a9b/poster-640.avif ...   # only these keys
 *
 * A deployed site still points at the files its own manifest lists, so delete
 * an old encode only once no live deployment (production, or a preview anyone
 * still opens) uses it.
 */

import { parseArgs } from "node:util";

import { BUCKET, bucket, keyOf, manifestFiles } from "./r2.mjs";

const { values, positionals } = parseArgs({ options: { yes: { type: "boolean" } }, allowPositionals: true });
const { client, url } = await bucket();

async function allKeys(): Promise<string[]> {
  const keys: string[] = [];
  let token: string | undefined;
  do {
    const query = new URLSearchParams({ "list-type": "2", ...(token ? { "continuation-token": token } : {}) });
    const response = await client.fetch(`${url("")}?${query}`);
    if (!response.ok) throw new Error(`list ${BUCKET}: ${response.status} ${await response.text()}`);
    const xml = await response.text();
    keys.push(...[...xml.matchAll(/<Key>([^<]+)<\/Key>/g)].map((m) => decodeXml(m[1])));
    token = /<IsTruncated>true<\/IsTruncated>/.test(xml) ? decodeXml(/<NextContinuationToken>([^<]+)</.exec(xml)![1]) : undefined;
  } while (token);
  return keys;
}

function decodeXml(text: string): string {
  return text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&amp;/g, "&");
}

const listed = new Set(manifestFiles().map((file) => keyOf(file.path)));
const targets = positionals.length ? positionals.map(keyOf) : (await allKeys()).filter((key) => !listed.has(key));

if (!targets.length) {
  console.log(`nothing to remove: every key in ${BUCKET} is in the manifest`);
  process.exit(0);
}
for (const key of targets) console.log(`${values.yes ? "deleting" : "unlisted"}  ${key}${listed.has(key) ? "  (the manifest lists this one)" : ""}`);
if (!values.yes) {
  console.log(`\n${targets.length} keys; run again with --yes to delete them`);
  process.exit(0);
}
for (const key of targets) {
  const response = await client.fetch(url(key), { method: "DELETE" });
  if (!response.ok && response.status !== 404) throw new Error(`DELETE ${key}: ${response.status}`);
}
console.log(`\ndeleted ${targets.length} keys from ${BUCKET}`);
