/**
 * Where media files are served from. Production points this at R2
 * (https://media.centshot.ai, docs/frontend-rebuild-prompt.md 17.9); without
 * it, paths resolve against the site itself, which serves `public/` -- how
 * development works, and how the legacy showcase files in git are served
 * until they move to R2.
 */
export const MEDIA_ORIGIN = (process.env.NEXT_PUBLIC_MEDIA_ORIGIN ?? "").replace(/\/$/, "");

export function mediaUrl(path: string): string {
  return `${MEDIA_ORIGIN}${path}`;
}
