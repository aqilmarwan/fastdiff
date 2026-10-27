import type { Metadata } from "next";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { notFound } from "next/navigation";

import { allMedia, byCategory, mediaById, type MediaItem } from "@/lib/media";
import { brandLabEnabled } from "@/lib/brand-lab/enabled";

import { MediaLab } from "./_components/MediaLab";

/**
 * /_media: every media component in every state, on real media
 * (docs/frontend-rebuild-prompt.md, phase M0). Development only, like /_brand.
 *
 * Clips encoded for the lab are read from public/m/_lab when present; the
 * parallax uses the production stills that have depth maps.
 */

export function generateMetadata(): Metadata {
  if (!brandLabEnabled()) return {};
  return { title: "Media lab", robots: { index: false } };
}

/** Clips encoded for the lab (web/scripts/media, --manifest public/m/_lab/manifest.json), if any. */
function labClips(): MediaItem[] {
  const path = join(process.cwd(), "public", "m", "_lab", "manifest.json");
  return existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as MediaItem[]) : [];
}

export default function MediaLabPage() {
  if (!brandLabEnabled()) notFound();
  const media = [...allMedia(), ...labClips()];
  return (
    <MediaLab
      stills={byCategory("photoreal", 8)}
      feed={[
        { id: "product", label: "Products & ads", items: byCategory("product", 12) },
        { id: "photoreal", label: "Photoreal", items: byCategory("photoreal", 12) },
      ]}
      pair={[mediaById("b1-fast"), mediaById("b1-max")].filter((item): item is MediaItem => Boolean(item))}
      parallax={[mediaById("e12"), mediaById("e15")].filter((item): item is MediaItem => Boolean(item?.depthMap))}
      clips={media.filter((item) => item.kind !== "still")}
    />
  );
}
