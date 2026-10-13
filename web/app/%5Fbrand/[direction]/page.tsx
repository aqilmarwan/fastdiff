import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { DIRECTIONS, direction } from "@/lib/brand-lab/directions";
import { brandLabEnabled } from "@/lib/brand-lab/enabled";

import { BrandLabShell } from "../_components/BrandLabShell";
import { Showcase } from "../_components/Showcase";

/** Nothing is prerendered when the lab is off, so no build output holds it. */
export function generateStaticParams() {
  return brandLabEnabled() ? DIRECTIONS.map((d) => ({ direction: d.id })) : [];
}

/** Gated here, not in the layout: see the note in ../layout.tsx. */
function enabledDirection(id: string) {
  if (!brandLabEnabled()) notFound();
  return direction(id);
}

export async function generateMetadata({ params }: { params: Promise<{ direction: string }> }): Promise<Metadata> {
  const found = enabledDirection((await params).direction);
  return {
    title: found ? `${found.letter}: ${found.name} · Brand lab` : "Brand lab",
    robots: { index: false, follow: false },
  };
}

export default async function DirectionPage({ params }: { params: Promise<{ direction: string }> }) {
  const found = enabledDirection((await params).direction);
  if (!found) notFound();
  return (
    <BrandLabShell>
      <Showcase dir={found} />
    </BrandLabShell>
  );
}
