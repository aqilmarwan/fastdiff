/**
 * The signature on a GPU app's callback (docs/video-launch-prompt.md, 9.1).
 *
 *   X-Signature: t=<unix seconds>,v1=<hex HMAC-SHA256 of "<t>.<raw body>">
 *
 * keyed with VIDEO_CALLBACK_SECRET, which only the web app and the GPU apps
 * hold. The timestamp is signed too and must be within five minutes, so a
 * captured callback cannot be replayed later; the handler is idempotent for
 * replays inside that window.
 */

import { createHmac, timingSafeEqual } from "node:crypto";

export const SIGNATURE_HEADER = "x-signature";
const TOLERANCE_SECONDS = 5 * 60;

function secret(): string {
  const value = process.env.VIDEO_CALLBACK_SECRET;
  if (!value) throw new Error("VIDEO_CALLBACK_SECRET is not set: GPU callbacks cannot be signed or checked.");
  return value;
}

function mac(timestamp: number, body: string): string {
  return createHmac("sha256", secret()).update(`${timestamp}.${body}`).digest("hex");
}

export function signCallback(body: string, now = Date.now()): string {
  const timestamp = Math.floor(now / 1000);
  return `t=${timestamp},v1=${mac(timestamp, body)}`;
}

/** Whether `header` is a valid, current signature of exactly `body`. */
export function verifyCallback(body: string, header: string | null, now = Date.now()): boolean {
  if (!header) return false;
  const parts = Object.fromEntries(header.split(",").map((part) => part.split("=", 2) as [string, string]));
  const timestamp = Number(parts.t);
  const given = parts.v1 ?? "";
  if (!Number.isInteger(timestamp) || Math.abs(now / 1000 - timestamp) > TOLERANCE_SECONDS) return false;
  const expected = mac(timestamp, body);
  return given.length === expected.length && timingSafeEqual(Buffer.from(given), Buffer.from(expected));
}
