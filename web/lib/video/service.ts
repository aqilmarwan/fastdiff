/**
 * Which video backend a mode's jobs go to, and who may make video at all.
 *
 *   VIDEO_BACKEND=demo        every mode on the in-process demo (development, previews)
 *   VIDEO_BACKENDS=mode=url,  otherwise: one served GPU app per mode (backend.ts)
 *
 *   VIDEO_ROLLOUT=off         no one (the default)
 *                 allowlist   the users or emails in VIDEO_ALLOWLIST (staged launch, V5)
 *                 all         everyone signed in
 *
 * A provisional mode -- priced before its engine was measured -- is never sold
 * on a real engine; on the demo backend it may be, since nothing is spent.
 */

import { eq } from "drizzle-orm";

import { invalidRequest } from "@/lib/api/errors";
import { db } from "@/lib/db";
import { users } from "@/lib/db/schema";
import type { VideoMode } from "@/lib/pricing/video";
import type { Actor } from "@/lib/repo/actor";

import { RemoteVideoBackend, type VideoBackend } from "./backend";
import { DemoVideoBackend } from "./demo-backend";
import { SIGNATURE_HEADER, signCallback } from "./signature";

let override: VideoBackend | null = null;
let demo: DemoVideoBackend | null = null;

/** Tests install their own backend; null restores the configured one. */
export function setVideoBackend(backend: VideoBackend | null): void {
  override = backend;
}

/** POST a signed callback, as a GPU app does. */
export async function postCallback(url: string, body: string): Promise<void> {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", [SIGNATURE_HEADER]: signCallback(body) }, body });
  if (!response.ok) throw new Error(`callback refused: ${response.status}`);
}

export function videoBackendFor(mode: VideoMode): VideoBackend {
  if (override) return override;
  if (process.env.VIDEO_BACKEND === "demo") return (demo ??= new DemoVideoBackend(postCallback));
  const entry = (process.env.VIDEO_BACKENDS ?? "")
    .split(",")
    .map((pair) => pair.trim().split("="))
    .find(([id]) => id === mode.id);
  if (!entry?.[1]) throw new Error(`No video service is configured for ${mode.label} (VIDEO_BACKENDS).`);
  return new RemoteVideoBackend(entry[1].replace(/\/$/, ""), process.env.VIDEO_BACKEND_TOKEN);
}

/** Whether a mode may be sold right now: a provisional one only where nothing is spent. */
export function assertModeOnSale(mode: VideoMode): void {
  if (mode.provisional && videoBackendFor(mode).kind !== "demo") {
    throw invalidRequest(`${mode.label} is not on sale yet: its price waits on its engine being measured.`);
  }
}

export type VideoRollout = "off" | "allowlist" | "all";

export function videoRollout(): VideoRollout {
  const value = process.env.VIDEO_ROLLOUT;
  return value === "all" || value === "allowlist" ? value : "off";
}

/**
 * Whether the public site sells video: the home page, pricing, models and the
 * nav say so only once everyone signed in can make a clip. During an allowlist
 * /video and its docs exist for those on it, unlinked.
 */
export function videoMarketed(): boolean {
  return videoRollout() === "all";
}

/** Whether this actor may make video. Visitors never may (decision 8). */
export async function videoAllowed(actor: Actor | null): Promise<boolean> {
  if (!actor || actor.via === "anonymous") return false;
  const rollout = videoRollout();
  if (rollout === "all") return true;
  if (rollout === "off") return false;
  const allowed = new Set((process.env.VIDEO_ALLOWLIST ?? "").split(",").map((entry) => entry.trim().toLowerCase()).filter(Boolean));
  if (allowed.has(actor.userId.toLowerCase())) return true;
  const [row] = await db.select({ email: users.email }).from(users).where(eq(users.id, actor.userId)).limit(1);
  return Boolean(row?.email && allowed.has(row.email.toLowerCase()));
}
