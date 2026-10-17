/**
 * Where media files are served from. Production points this at R2
 * (https://media.centshot.ai, docs/frontend-rebuild-prompt.md 17.9); without
 * it, paths resolve against the site itself, which serves `public/` -- how
 * development works, and how the legacy showcase files in git are served
 * until they move to R2.
 */
export const MEDIA_ORIGIN = (process.env.NEXT_PUBLIC_MEDIA_ORIGIN ?? "").replace(/\/$/, "");

/**
 * Whether files under /m/ can be served here. They are content-addressed and
 * kept out of git (R2's, 17.9), so they exist only behind a media origin, or in
 * public/m on a machine that rendered them, which says so with
 * NEXT_PUBLIC_MEDIA_LOCAL=1. Anywhere else, items made of them are left out
 * rather than shown as broken media.
 */
export const MEDIA_HOSTED = Boolean(MEDIA_ORIGIN) || process.env.NEXT_PUBLIC_MEDIA_LOCAL === "1";

/** A path that lives on the media origin rather than in the site's own public/. */
export const onMediaHost = (path: string): boolean => path.startsWith("/m/");

export function mediaUrl(path: string): string {
  return `${MEDIA_ORIGIN}${path}`;
}
