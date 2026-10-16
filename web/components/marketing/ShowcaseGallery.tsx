"use client";

import Image from "next/image";
import Link from "next/link";
import { useState } from "react";

import { FOCUS_RING, PriceTag } from "@/components/ui";
import { microsToUsd, modeById } from "@/lib/pricing/config";
import type { ShowcaseImage } from "@/lib/showcase/types";

type Category = { id: string; label: string; images: ShowcaseImage[] };

/**
 * Real outputs, by what people make with them, each with its price -- the
 * receipt as a gallery. Every tile opens the studio on its prompt: browsing
 * turns straight into making.
 *
 * The prompt and mode sit under each image rather than in a hover overlay, so
 * they are there on a phone, where nothing hovers.
 */
export function ShowcaseGallery({ categories }: { categories: Category[] }) {
  const [active, setActive] = useState(categories[0]?.id);
  const current = categories.find((category) => category.id === active) ?? categories[0];
  if (!current) return null;

  return (
    <div>
      <div role="tablist" aria-label="What people make" className="mb-8 flex flex-wrap gap-2">
        {categories.map((category) => (
          <button
            key={category.id}
            type="button"
            role="tab"
            aria-selected={category.id === current.id}
            aria-controls={`showcase-${category.id}`}
            onClick={() => setActive(category.id)}
            className={`border px-4 py-2 text-sm transition ${FOCUS_RING} ${
              category.id === current.id ? "border-fg bg-fg text-ink" : "border-line text-muted hover:border-line-strong hover:text-fg"
            }`}
          >
            {category.label}
          </button>
        ))}
      </div>

      <ul id={`showcase-${current.id}`} role="tabpanel" className="grid grid-cols-2 gap-x-3 gap-y-6 md:grid-cols-3 lg:grid-cols-4">
        {current.images.map((image) => (
          <li key={image.id}>
            <Link
              href={`/studio?${new URLSearchParams({ prompt: image.prompt })}`}
              className={`group block ${FOCUS_RING}`}
              aria-label={`Make this in the studio: ${image.prompt}`}
            >
              <div className="relative aspect-square overflow-hidden bg-panel">
                <Image
                  src={`/showcase/${image.id}-384.webp`}
                  alt=""
                  width={384}
                  height={384}
                  sizes="(min-width: 1024px) 18rem, (min-width: 768px) 30vw, 45vw"
                  className="size-full object-cover transition duration-(--duration-slow) ease-editorial group-hover:scale-[1.04]"
                />
                <span className="absolute bottom-2 left-2">
                  <PriceTag usd={microsToUsd(image.priceMicros)} />
                </span>
                <span className="absolute top-2 right-2 bg-ink/80 px-2 py-0.5 text-xs text-fg opacity-0 transition group-hover:opacity-100 group-focus-visible:opacity-100">
                  Make this
                </span>
              </div>
              <p className="mt-2 line-clamp-2 text-sm text-muted group-hover:text-fg">{image.prompt}</p>
              <p className="mt-0.5 text-xs text-faint">
                {modeById(image.mode)?.label} · seed {image.seed}
              </p>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
