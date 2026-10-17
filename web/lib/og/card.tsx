/**
 * Open Graph cards (docs/frontend-rebuild-prompt.md, 18.5 K): what a shared
 * link shows. Built from real outputs with their prices -- the receipt, even
 * in a link preview -- in the brand's display face.
 *
 * Rendered at build time by next/og (satori). It needs static fonts
 * (app/_og) and PNG or JPEG images, so the WebP posters are converted here.
 */

import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { ImageResponse } from "next/og";
import sharp from "sharp";

import { BRAND } from "@/lib/brand";
import { posterFor, type MediaItem } from "@/lib/media";
import { formatUsd } from "@/lib/pricing/format";
import { microsToUsd } from "@/lib/pricing/config";

export const OG_SIZE = { width: 1200, height: 630 };

const INK = "#0f0f0f";
const FG = "#f2efe6";
const MUTED = "#a6a29a";
const PRICE = "#7df0a0";
const ON_PRICE = "#0f0f0f";

const root = process.cwd();
const fonts = async () => [
  { name: "Display", data: await readFile(join(root, "app/_og/ArchivoExpanded-ExtraBold.ttf")), weight: 800 as const },
  { name: "Text", data: await readFile(join(root, "app/_og/Archivo-Medium.ttf")), weight: 500 as const },
];

/** A poster as a JPEG data URI satori can draw; null when its file is not local (it lives on R2). */
async function still(item: MediaItem, width: number): Promise<string | null> {
  const poster = posterFor(item, width);
  try {
    const bytes = await readFile(join(root, "public", poster.path));
    const jpeg = await sharp(bytes).resize(width, width, { fit: "cover" }).jpeg({ quality: 82 }).toBuffer();
    return `data:image/jpeg;base64,${jpeg.toString("base64")}`;
  } catch {
    return null;
  }
}

type Card = { kicker: string; title: string; line: string; items: MediaItem[] };

export async function ogCard({ kicker, title, line, items }: Card): Promise<ImageResponse> {
  // The first four that can be drawn here: an item whose files live on the
  // media origin is skipped for the next, rather than leaving a gap.
  const tiles = (await Promise.all(items.map(async (item) => ({ item, src: await still(item, 260) }))))
    .filter((tile): tile is { item: MediaItem; src: string } => tile.src !== null)
    .slice(0, 4);
  const mark = `data:image/svg+xml;base64,${(await readFile(join(root, "public/favicon.svg"))).toString("base64")}`;

  return new ImageResponse(
    (
      <div style={{ display: "flex", width: "100%", height: "100%", background: INK, color: FG, padding: 64, fontFamily: "Text" }}>
        <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", flex: 1, paddingRight: 48 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
            {/* eslint-disable-next-line @next/next/no-img-element -- satori draws <img>, not next/image */}
            <img src={mark} width={40} height={40} alt="" />
            <span style={{ fontFamily: "Display", fontSize: 30 }}>{BRAND.name}</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <span style={{ fontSize: 22, letterSpacing: 3, color: MUTED, textTransform: "uppercase" }}>{kicker}</span>
            <span style={{ fontFamily: "Display", fontSize: 64, lineHeight: 1.0, marginTop: 18 }}>{title}</span>
          </div>
          <div style={{ display: "flex" }}>
            <span style={{ background: PRICE, color: ON_PRICE, padding: "10px 16px", fontSize: 26 }}>{line}</span>
          </div>
        </div>
        {tiles.length === 4 ? (
          <div style={{ display: "flex", flexWrap: "wrap", width: 532, gap: 12, alignContent: "center" }}>
            {tiles.map(({ item, src }) => (
              <div key={item.id} style={{ display: "flex", position: "relative", width: 260, height: 245 }}>
                {/* eslint-disable-next-line @next/next/no-img-element -- satori draws <img>, not next/image */}
                <img src={src} width={260} height={245} style={{ objectFit: "cover" }} alt="" />
                <span
                  style={{ position: "absolute", left: 10, bottom: 10, background: PRICE, color: ON_PRICE, padding: "3px 8px", fontSize: 18 }}
                >
                  {formatUsd(microsToUsd(item.priceMicros))}
                </span>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    ),
    { ...OG_SIZE, fonts: await fonts() },
  );
}
