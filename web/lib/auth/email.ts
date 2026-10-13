/**
 * Email sign-in: a magic link, sent through Resend.
 *
 * On only when both the key and a from-address are set; the from-address must
 * be on a domain verified in Resend, or every send fails. Until then the
 * sign-in page shows no email form, rather than one that cannot deliver.
 */

import { BRAND } from "@/lib/brand";

export function emailSignInEnabled(): boolean {
  return Boolean(process.env.AUTH_RESEND_KEY && process.env.AUTH_EMAIL_FROM);
}

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

/** The sign-in email, in the brand's colours, with a plain-text twin for clients that show no HTML. */
export function signInEmail(url: string): { subject: string; html: string; text: string } {
  const href = escapeHtml(url);
  return {
    subject: `Sign in to ${BRAND.name}`,
    text: `Sign in to ${BRAND.name}:\n\n${url}\n\nThe link works once and expires in 24 hours. If you did not ask for it, ignore this email.`,
    html: `<!doctype html>
<html><body style="margin:0;background:#0f0f0f;color:#f6f1e7;font-family:Helvetica,Arial,sans-serif">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="padding:40px 16px">
    <tr><td align="center">
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:480px">
        <tr><td style="font-size:28px;font-weight:800;letter-spacing:-0.03em;padding-bottom:24px">${escapeHtml(BRAND.name)}</td></tr>
        <tr><td style="font-size:16px;line-height:1.55;padding-bottom:28px;color:#b3ac9f">Here is your sign-in link. It works once and expires in 24 hours.</td></tr>
        <tr><td><a href="${href}" style="display:inline-block;background:#3d63ff;color:#ffffff;text-decoration:none;font-weight:600;font-size:16px;padding:14px 24px">Sign in to ${escapeHtml(BRAND.name)}</a></td></tr>
        <tr><td style="font-size:13px;line-height:1.55;padding-top:28px;color:#99938a">If you did not ask to sign in, ignore this email; nothing happens without the link.</td></tr>
      </table>
    </td></tr>
  </table>
</body></html>`,
  };
}

/** Auth.js's send hook: the branded email above, through Resend's API. */
export async function sendSignInEmail({
  identifier,
  url,
  provider,
}: {
  identifier: string;
  url: string;
  provider: { apiKey?: string; from?: string };
}): Promise<void> {
  const { subject, html, text } = signInEmail(url);
  const response = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: { Authorization: `Bearer ${provider.apiKey}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from: provider.from, to: identifier, subject, html, text }),
  });
  if (!response.ok) throw new Error(`Resend refused the sign-in email: ${response.status} ${await response.text()}`);
}
