import { preconnect } from "react-dom";

/**
 * Where media files are served from: R2 at https://media.centshot.ai
 * (docs/frontend-rebuild-prompt.md 17.9), for production, previews, and any
 * machine that wants the site's media without rendering it. Without it, paths
 * resolve against the site itself, which serves `public/` -- how a machine
 * that rendered the files shows them (NEXT_PUBLIC_MEDIA_LOCAL below).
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

/**
 * Open the connection to the media origin while the HTML is still arriving,
 * on pages that show media (17.9). Not crossorigin: posters and clips load as
 * plain <img> and <video>, so that is the connection they reuse.
 */
export function preconnectMedia(): void {
  if (MEDIA_ORIGIN) preconnect(MEDIA_ORIGIN);
}

export function mediaUrl(path: string): string {
  return `${MEDIA_ORIGIN}${path}`;
}
