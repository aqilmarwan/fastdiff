"use client";

import Image from "next/image";
import { useEffect, useRef, useState } from "react";

import { PriceTag } from "@/components/ui";
import { microsToUsd } from "@/lib/pricing/config";
import { formatSeconds, formatUsd } from "@/lib/pricing/format";
import type { ShowcaseImage } from "@/lib/showcase/types";

type Phase = "done" | "typing" | "rendering" | "resolving";

const TYPE_MS = 32;
const RENDER_MS = 1600;
const HOLD_MS = 4200;

/**
 * The product in one loop: a prompt types itself, four tiles render, four
 * real images resolve with their prices, and the receipt prints.
 *
 * The images and numbers are a real batch (lib/showcase/manifest.json): the
 * same prompt and seeds make them again through the API. The server renders
 * the finished frame, so the first paint -- and anyone without JavaScript, or
 * who prefers reduced motion -- sees the result, not an empty box; the loop
 * starts after a beat, and only while the demo is on screen.
 */
export function HeroDemo({ images, saving }: { images: ShowcaseImage[]; saving: string | null }) {
  const [phase, setPhase] = useState<Phase>("done");
  const [typed, setTyped] = useState(images[0].prompt.length);
  const [elapsed, setElapsed] = useState(0);
  const root = useRef<HTMLDivElement>(null);

  const prompt = images[0].prompt;
  const total = images.reduce((sum, image) => sum + image.priceMicros, 0);
  const each = images.reduce((sum, image) => sum + image.seconds, 0) / images.length;

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    let visible = false;
    let timers: ReturnType<typeof setTimeout>[] = [];
    const later = (ms: number, fn: () => void) => timers.push(setTimeout(fn, ms));
    const clear = () => {
      timers.forEach(clearTimeout);
      timers = [];
    };

    const cycle = () => {
      if (!visible) return;
      setPhase("typing");
      setTyped(0);
      for (let i = 1; i <= prompt.length; i++) later(i * TYPE_MS, () => setTyped(i));
      const typedAt = prompt.length * TYPE_MS + 250;
      later(typedAt, () => setPhase("rendering"));
      for (let t = 0; t <= RENDER_MS; t += 100) later(typedAt + t, () => setElapsed(t / 1000));
      later(typedAt + RENDER_MS, () => setPhase("resolving"));
      later(typedAt + RENDER_MS + 900, () => setPhase("done"));
      later(typedAt + RENDER_MS + 900 + HOLD_MS, cycle);
    };

    const observer = new IntersectionObserver(([entry]) => {
      const was = visible;
      visible = entry.isIntersecting;
      if (visible && !was) later(2200, cycle);
      if (!visible) clear();
    });
    if (root.current) observer.observe(root.current);
    return () => {
      observer.disconnect();
      clear();
    };
  }, [prompt]);

  const showImages = phase === "resolving" || phase === "done";

  return (
    <div ref={root} className="border border-line bg-ink-2 p-3" aria-label="How it works: a prompt, four images, a receipt">
      <p className="flex min-h-12 items-center border border-control bg-ink px-3 py-2 text-sm text-fg" aria-hidden>
        <span>
          {prompt.slice(0, typed)}
          {phase === "typing" ? <span className="ml-px inline-block h-4 w-px animate-caret bg-fg align-middle" /> : null}
        </span>
      </p>
      {/* The finished prompt for screen readers, without the typing. */}
      <p className="sr-only">Prompt: {prompt}</p>

      <div className="mt-3 grid grid-cols-2 gap-2">
        {images.map((image, index) => (
          <div key={image.id} className="relative aspect-square overflow-hidden bg-panel">
            {showImages ? (
              <>
                <Image
                  src={`/showcase/${image.id}.webp`}
                  alt={index === 0 ? image.prompt : ""}
                  width={768}
                  height={768}
                  sizes="(min-width: 1024px) 15rem, 45vw"
                  priority={index === 0}
                  className={`size-full object-cover ${phase === "resolving" ? "animate-resolve" : ""}`}
                  style={phase === "resolving" ? { animationDelay: `${index * 130}ms` } : undefined}
                />
                <span
                  className={`absolute bottom-2 left-2 ${phase === "resolving" ? "animate-pop" : ""}`}
                  style={phase === "resolving" ? { animationDelay: `${450 + index * 130}ms` } : undefined}
                >
                  <PriceTag usd={microsToUsd(image.priceMicros)} />
                </span>
              </>
            ) : (
              <div className="grid size-full place-items-center" aria-hidden>
                {phase === "rendering" ? (
                  <span className="font-mono text-xs tabular-nums text-muted">{elapsed.toFixed(1)}s</span>
                ) : null}
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="mt-3 min-h-14">
        {phase === "done" ? (
          <p className="animate-print bg-price px-3 py-2.5 text-sm text-on-price">
            <span className="font-semibold tabular-nums">
              {images.length} images · {formatUsd(microsToUsd(total))}
            </span>
            {" · "}
            <span className="tabular-nums">about {formatSeconds(each)} each</span>
            {saving ? <span className="block text-xs opacity-80">{saving}</span> : null}
          </p>
        ) : null}
      </div>
    </div>
  );
}
