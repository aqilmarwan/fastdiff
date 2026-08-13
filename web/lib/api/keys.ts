/**
 * API key minting and verification.
 *
 * A key is `fd_live_` + 32 bytes of CSPRNG entropy, base64url encoded. Only its
 * SHA-256 hash is ever stored; the plaintext is returned exactly once, at
 * creation, and is unrecoverable afterwards.
 *
 * On SHA-256 vs argon2: slow KDFs exist to make *guessing* expensive, which
 * matters for passwords because they are low entropy. There is nothing to guess
 * here -- 256 bits of randomness is not brute-forceable regardless of hash
 * speed -- and a deliberately slow hash would tax every authenticated request.
 * Lookup is a single indexed equality on the hash, so verification does no
 * secret-dependent comparison of its own.
 */

import { createHash, randomBytes } from "node:crypto";

const LIVE_PREFIX = "fd_live_";

/** Characters of plaintext kept for display, e.g. `fd_live_A3kZ9q`. */
const DISPLAY_CHARS = 6;

export type MintedKey = {
  /** Shown to the user once and never persisted. */
  plaintext: string;
  hash: string;
  prefix: string;
};

export function mintKey(): MintedKey {
  const plaintext = LIVE_PREFIX + randomBytes(32).toString("base64url");
  return {
    plaintext,
    hash: hashKey(plaintext),
    prefix: plaintext.slice(0, LIVE_PREFIX.length + DISPLAY_CHARS),
  };
}

export function hashKey(plaintext: string): string {
  return createHash("sha256").update(plaintext, "utf8").digest("hex");
}

/**
 * Pull a bearer token out of an Authorization header.
 *
 * Returns null for anything that isn't a plausibly-shaped key so that a
 * malformed header costs a string check rather than a database round trip.
 */
export function bearerFrom(header: string | null): string | null {
  if (!header) return null;
  const [scheme, ...rest] = header.split(" ");
  if (scheme?.toLowerCase() !== "bearer") return null;
  const token = rest.join(" ").trim();
  if (!token.startsWith(LIVE_PREFIX) || token.length < LIVE_PREFIX.length + 16) {
    return null;
  }
  return token;
}
