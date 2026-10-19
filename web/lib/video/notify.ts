/**
 * "Your clip is ready" (docs/video-launch-prompt.md, decision 9): an email when
 * a clip finishes, for those who asked for one in settings. Off by default.
 *
 * Sent through Resend with the sign-in email's key and from-address
 * (lib/auth/email.ts); with those unset, nothing is sent and nothing fails.
 */

import { eq } from "drizzle-orm";

import { BRAND } from "@/lib/brand";
import { db } from "@/lib/db";
import { userSettings, users, type Generation } from "@/lib/db/schema";
import { videoModeById } from "@/lib/pricing/video";

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

export function clipReadyEmail(job: Pick<Generation, "id" | "mode" | "prompt">, origin: string): { subject: string; html: string; text: string } {
  const mode = videoModeById(job.mode ?? "")?.label ?? "Video";
  const url = `${origin}/library/${job.id}`;
  const prompt = job.prompt.length > 140 ? `${job.prompt.slice(0, 137)}...` : job.prompt;
  return {
    subject: `Your ${mode} clip is ready`,
    text: `Your ${mode} clip is ready:\n\n"${prompt}"\n\n${url}\n\nYou asked for these emails in your ${BRAND.name} settings; turn them off there.`,
    html: `<!doctype html>
<html><body style="margin:0;background:#0f0f0f;color:#f6f1e7;font-family:Helvetica,Arial,sans-serif">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="padding:40px 16px">
    <tr><td align="center">
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:480px">
        <tr><td style="font-size:28px;font-weight:800;letter-spacing:-0.03em;padding-bottom:24px">${escapeHtml(BRAND.name)}</td></tr>
        <tr><td style="font-size:16px;line-height:1.55;padding-bottom:12px">Your ${escapeHtml(mode)} clip is ready.</td></tr>
        <tr><td style="font-size:15px;line-height:1.55;padding-bottom:28px;color:#b3ac9f">&ldquo;${escapeHtml(prompt)}&rdquo;</td></tr>
        <tr><td><a href="${escapeHtml(url)}" style="display:inline-block;background:#3d63ff;color:#ffffff;text-decoration:none;font-weight:600;font-size:16px;padding:14px 24px">Watch it</a></td></tr>
        <tr><td style="font-size:13px;line-height:1.55;padding-top:28px;color:#99938a">You asked for these emails in your settings; turn them off there.</td></tr>
      </table>
    </td></tr>
  </table>
</body></html>`,
  };
}

export async function notifyClipReady(job: Pick<Generation, "id" | "ownerId" | "mode" | "prompt">): Promise<boolean> {
  const key = process.env.AUTH_RESEND_KEY;
  const from = process.env.AUTH_EMAIL_FROM;
  if (!key || !from) return false;
  const [row] = await db
    .select({ email: users.email, notify: userSettings.notifyVideoEmail })
    .from(users)
    .leftJoin(userSettings, eq(userSettings.ownerId, users.id))
    .where(eq(users.id, job.ownerId))
    .limit(1);
  if (!row?.email || !row.notify) return false;
  const origin = (process.env.AUTH_URL ?? "").replace(/\/$/, "");
  const { subject, html, text } = clipReadyEmail(job, origin);
  const response = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from, to: row.email, subject, html, text }),
  });
  if (!response.ok) throw new Error(`Resend refused the clip email: ${response.status}`);
  return true;
}
