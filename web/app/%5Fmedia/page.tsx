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
 * Lab fixtures -- depth maps computed for a still before production has made
 * real ones -- are read from public/m/_lab when present, and labelled as
 * fixtures on the page. Clips appear once production has rendered them.
 */

export function generateMetadata(): Metadata {
  if (!brandLabEnabled()) return {};
  return { title: "Media lab", robots: { index: false } };
}

function withLabDepth(item: MediaItem | undefined): MediaItem | null {
  if (!item) return null;
  const path = `/m/_lab/${item.id}-depth.png`;
  if (!existsSync(join(process.cwd(), "public", path))) return null;
  return { ...item, depthMap: { path, format: "png", width: 384, height: 384, bytes: 0 } };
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
      pair={[mediaById("photoreal-003"), mediaById("photoreal-005")].filter((item): item is MediaItem => Boolean(item))}
      parallax={[withLabDepth(mediaById("photoreal-021")), withLabDepth(mediaById("product-005"))].filter(
        (item): item is MediaItem => item !== null,
      )}
      clips={media.filter((item) => item.kind !== "still")}
    />
  );
}
