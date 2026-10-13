import type { Metadata } from "next";

import { Studio } from "@/components/studio/Studio";
import { BRAND } from "@/lib/brand";
import { modeCards } from "@/lib/studio/modes";

export const metadata: Metadata = {
  title: "Studio",
  description: `Make images for a fraction of a cent each, with a receipt for every one. Your first batch is free, no account needed.`,
  openGraph: { title: `${BRAND.name} Studio` },
};

/**
 * `?prompt=` arrives from the home page's prompt box; `go=1` makes it at once,
 * so the first image is one keystroke from landing, not three.
 */
export default async function StudioPage({
  searchParams,
}: {
  searchParams: Promise<{ prompt?: string; go?: string }>;
}) {
  const { prompt, go } = await searchParams;
  return <Studio modes={modeCards()} initialPrompt={prompt?.slice(0, 2000) ?? ""} autoGenerate={go === "1"} />;
}
