/**
 * "Reimagined" (docs/frontend-rebuild-prompt.md, 18.15): famous public-domain
 * originals beside what our models made of them from words alone, each a drag
 * slider. The original is letterboxed, credited and labelled as not ours; ours
 * carries its receipt and opens the studio on its prompt.
 */

import Link from "next/link";

import { CompareSlider } from "@/components/media";
import { FOCUS_RING, PriceTag } from "@/components/ui";
import { makeThisHref, type MediaItem, type Original } from "@/lib/media";
import { microsToUsd } from "@/lib/pricing/config";

export type ReimaginedPair = { item: MediaItem; original: Original };

const SIZES = "(min-width: 1024px) 22rem, (min-width: 640px) 45vw, 100vw";

export function Reimagined({ pairs }: { pairs: ReimaginedPair[] }) {
  return (
    <ul className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4 lg:gap-4">
      {pairs.map(({ item, original }) => (
        <li key={item.id}>
          <figure>
            <CompareSlider
              // Short, so it never crosses the handle at the midpoint; the licence is in the caption.
              left={{ original, label: "Original" }}
              right={{ item, label: "Reimagined" }}
              sizes={SIZES}
              ariaLabel={`${original.name}: the original against the image made from words`}
            />
            <figcaption className="mt-3">
              <div className="flex items-baseline justify-between gap-3">
                <p className="text-fg">{original.name}</p>
                <Link
                  href={makeThisHref(item)}
                  className={`flex shrink-0 items-center gap-2 text-sm text-muted hover:text-fg ${FOCUS_RING}`}
                  aria-label={`Make this: ${item.prompts[0]}`}
                >
                  Make this <PriceTag usd={microsToUsd(item.priceMicros)} unit="image" />
                </Link>
              </div>
              <p className="mt-1 line-clamp-3 text-sm text-muted">{item.prompts[0]}</p>
              <p className="mt-2 text-xs text-faint">
                Original: {original.work}.{" "}
                <a href={original.sourcePage} target="_blank" rel="noreferrer" className={`underline underline-offset-2 hover:text-fg ${FOCUS_RING}`}>
                  {original.license}, via Wikimedia Commons
                </a>
              </p>
            </figcaption>
          </figure>
        </li>
      ))}
    </ul>
  );
}
