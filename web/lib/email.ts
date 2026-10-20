/**
 * Transactional email through Resend, with the sign-in email's key and
 * from-address (lib/auth/email.ts). Unconfigured, nothing is sent and nothing
 * fails: the caller learns it was not sent.
 */

export type Email = { to: string | string[]; subject: string; html: string; text: string };

export function emailConfigured(): boolean {
  return Boolean(process.env.AUTH_RESEND_KEY && process.env.AUTH_EMAIL_FROM);
}

/** Send one email; false when email is not configured, an error when Resend refuses it. */
export async function sendEmail({ to, subject, html, text }: Email): Promise<boolean> {
  const key = process.env.AUTH_RESEND_KEY;
  const from = process.env.AUTH_EMAIL_FROM;
  if (!key || !from) return false;
  const response = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from, to, subject, html, text }),
  });
  if (!response.ok) throw new Error(`Resend refused "${subject}": ${response.status}`);
  return true;
}
