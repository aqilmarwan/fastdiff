/**
 * Who may use the admin views: the emails in ADMIN_EMAILS (comma-separated).
 * Everyone else gets a 404, not a 403: the admin views do not exist for them.
 */
export function isAdmin(email: string | null | undefined): boolean {
  if (!email) return false;
  const admins = (process.env.ADMIN_EMAILS ?? "").split(",").map((entry) => entry.trim().toLowerCase()).filter(Boolean);
  return admins.includes(email.toLowerCase());
}
