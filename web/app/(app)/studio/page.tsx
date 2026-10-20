import type { Metadata } from "next";

import { StudioShell } from "@/components/studio/StudioShell";
import type { Start } from "@/components/studio/video/VideoStudio";
import { fetchVariants } from "@/lib/api/inference";
import { auth } from "@/lib/auth";
import { BRAND } from "@/lib/brand";
import { allMedia } from "@/lib/media";
import { preconnectMedia } from "@/lib/media/origin";
import type { Actor } from "@/lib/repo/actor";
import { getGeneration } from "@/lib/repo/generations";
import { modeCards } from "@/lib/studio/modes";
import { presetById } from "@/lib/video/presets";
import { videoAllowed, videoRollout } from "@/lib/video/service";

export const metadata: Metadata = {
  title: "Studio",
  description: `Make images for a fraction of a cent each, with a receipt for every one. Your first batch is free, no account needed.`,
  openGraph: { title: `${BRAND.name} Studio` },
};

/**
 * `?prompt=` arrives from the home page's prompt box; `go=1` makes it at once,
 * so the first image is one keystroke from landing, not three. `?tab=video`
 * opens the Video side, and `&image=<id>` (Animate, from the library) arrives
 * with one of your images already chosen as the start.
 */
export default async function StudioPage({
  searchParams,
}: {
  searchParams: Promise<{ prompt?: string; go?: string; tab?: string; image?: string; preset?: string }>;
}) {
  const { prompt, go, tab, image, preset } = await searchParams;
  const session = await auth();
  const actor: Actor | null = session?.user?.id ? { userId: session.user.id, apiKeyId: null, via: "session" } : null;
  // Everyone sees the Video tab once it is on for all (visitors find a sign-up
  // wall behind it); during an allowlist, only those on it do.
  const rollout = videoRollout();
  const video = rollout === "all" || (rollout === "allowlist" && (await videoAllowed(actor)));
  const start = video && actor && image ? await startImage(actor, image) : null;
  // The shapes each mode can make, from the engines themselves; square if the
  // backend cannot be asked right now.
  const sizes = new Map(
    (await fetchVariants().catch(() => [])).map((variant) => [variant.id, variant.sizes ?? [[1024, 1024]]]),
  );
  preconnectMedia();
  const showcase = allMedia().filter((item) => item.category === "studio" && item.kind === "resolve");
  return (
    <StudioShell
      image={{ modes: modeCards(sizes), initialPrompt: tab === "video" ? "" : (prompt?.slice(0, 2000) ?? ""), autoGenerate: go === "1" && tab !== "video", showcase }}
      video={video}
      initialTab={tab === "video" || start ? "video" : "image"}
      initialStart={start}
      initialPreset={presetById(preset)?.id ?? null}
      initialVideoPrompt={tab === "video" ? (prompt?.slice(0, 2000) ?? "") : ""}
    />
  );
}

/** One of the viewer's own finished images, as a start image; anything else is ignored. */
async function startImage(actor: Actor, id: string): Promise<Start | null> {
  const job = await getGeneration(actor, id).catch(() => null);
  if (!job || job.kind !== "image" || job.status !== "succeeded") return null;
  return { kind: "library", id: job.id, width: job.width, height: job.height, prompt: job.prompt };
}
