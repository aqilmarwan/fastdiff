/**
 * Content checks (docs/video-launch-prompt.md, section 10; docs/moderation.md),
 * and the record of every decision they make.
 *
 *   prompts  word rules in this process (rules.ts), before anything is charged;
 *   images   the self-hosted image service (serverless/modal_moderation.py):
 *            an uploaded start image before it can be used, and a clip's
 *            frames before it is delivered (the GPU apps call it themselves).
 *
 * Every check is logged to moderation_events with what decided it, so a
 * threshold changed later can be judged against what it would have done.
 */

import { contentBlocked } from "@/lib/api/errors";
import { db } from "@/lib/db";
import { moderationEvents } from "@/lib/db/schema";

import { RULES_VERSION, checkPrompt } from "./rules";

export type ImageCheck = {
  verdict: "allow" | "review" | "block";
  reason: string | null;
  scores: Record<string, number>;
  classifier: string;
  version: string;
};

type ImageChecker = (image: Uint8Array) => Promise<ImageCheck>;

/** The image service, over HTTP: MODERATION_URL and MODERATION_TOKEN. */
async function remoteImageCheck(image: Uint8Array): Promise<ImageCheck> {
  const url = process.env.MODERATION_URL;
  const token = process.env.MODERATION_TOKEN;
  if (!url || !token) throw new Error("Image checks are not configured: set MODERATION_URL and MODERATION_TOKEN.");
  const response = await fetch(`${url.replace(/\/$/, "")}/image`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify({ image: Buffer.from(image).toString("base64") }),
    // A cold service takes about 13 s to load its models.
    signal: AbortSignal.timeout(60_000),
  });
  if (!response.ok) throw new Error(`The image check failed: ${response.status}`);
  return (await response.json()) as ImageCheck;
}

let imageChecker: ImageChecker = remoteImageCheck;

/** Tests install a fake image service; null restores the real one. */
export function setImageChecker(checker: ImageChecker | null): void {
  imageChecker = checker ?? remoteImageCheck;
}

/**
 * Check a prompt; throw content_blocked if it is refused. Refusals are logged;
 * allowed prompts are not, since every prompt is already on its job.
 */
export async function assertPromptAllowed(ownerId: string, prompt: string): Promise<void> {
  const check = checkPrompt(prompt);
  if (check.verdict === "allow") return;
  await db.insert(moderationEvents).values({
    ownerId,
    subject: "prompt",
    verdict: "block",
    classifier: "rules",
    version: RULES_VERSION,
    scores: {},
    reason: `${check.rule}: ${check.reason}`,
  });
  throw contentBlocked(check.reason!);
}

/** Check an uploaded image and log the decision. */
export async function checkUploadImage(ownerId: string, uploadId: string, image: Uint8Array): Promise<ImageCheck> {
  const check = await imageChecker(image);
  await db.insert(moderationEvents).values({
    ownerId,
    subject: "upload",
    verdict: check.verdict,
    classifier: check.classifier,
    version: check.version,
    scores: check.scores,
    reason: check.reason,
    uploadId,
  });
  return check;
}
