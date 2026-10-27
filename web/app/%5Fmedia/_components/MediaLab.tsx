"use client";

import { m } from "motion/react";
import { useState, type ReactNode } from "react";

import {
  CompareSlider,
  Counter,
  Feed,
  MotionMedia,
  MotionPrefsOverride,
  NoiseReveal,
  Parallax,
  PauseMotion,
  Poster,
  Resolve,
  ScrollStory,
  useChapterProgress,
  type FeedTab,
} from "@/components/media";
import { HowItsCheaper } from "@/components/marketing/HowItsCheaper";
import { Stage } from "@/components/marketing/Stage";
import { Button } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import type { MediaItem } from "@/lib/media";

type Props = { stills: MediaItem[]; feed: FeedTab[]; pair: MediaItem[]; parallax: MediaItem[]; clips: MediaItem[] };

const STATES = [
  { id: "live", label: "Live (your settings)", value: null },
  { id: "still", label: "Reduced motion or paused", value: { animate: false, play: false } },
  { id: "save-data", label: "Save-Data (motion, no video)", value: { saveData: true, play: false } },
] as const;

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="border-t border-line py-14">
      <h2 className="display text-3xl">{title}</h2>
      {note ? <p className="mt-2 max-w-2xl text-sm text-muted">{note}</p> : null}
      <div className="mt-8">{children}</div>
    </section>
  );
}

export function MediaLab({ stills, feed, pair, parallax, clips }: Props) {
  const [state, setState] = useState<(typeof STATES)[number]["id"]>("live");
  const [replay, setReplay] = useState(0);
  const override = STATES.find((option) => option.id === state)!.value;
  const body = (
    <>
      <Section title="NoiseReveal" note="Media resolves out of noise. Scroll these into view, or replay.">
        <Button variant="secondary" size="sm" onClick={() => setReplay((n) => n + 1)}>
          Replay
        </Button>
        <div key={replay} className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-4">
          {stills.slice(0, 4).map((item) => (
            <NoiseReveal key={item.id} trigger="mount" className="aspect-square overflow-hidden bg-panel">
              <Poster item={item} sizes="25vw" />
            </NoiseReveal>
          ))}
        </div>
      </Section>

      <Section title="Parallax" note="Hover with a mouse. Production stills with their depth maps (Depth Anything V2 Small).">
        {parallax.length ? (
          <div className="grid grid-cols-2 gap-3">
            {parallax.map((item) => (
              <Parallax key={item.id} item={item} sizes="50vw" />
            ))}
          </div>
        ) : (
          <p className="text-sm text-faint">No lab depth maps in public/m/_lab yet.</p>
        )}
      </Section>

      <Section title="CompareSlider" note="Mechanics only: two different stills. Production pairs are Fast and Max at the same seed.">
        {pair.length === 2 ? (
          <CompareSlider
            sizes="(min-width: 1024px) 48rem, 100vw"
            className="max-w-3xl"
            left={{ item: pair[0], label: "Fast · $0.0014" }}
            right={{ item: pair[1], label: "Max · $0.0019" }}
          />
        ) : null}
      </Section>

      <Section title="Counter">
        <p className="display text-6xl">
          <Counter value={714} format="integer" /> <span className="text-muted">images per $1</span>
        </p>
        <p className="mt-4 text-3xl">
          <Counter value={0.0014} format="usd" className="text-price" />
        </p>
      </Section>

      <Section title="Resolve and loops" note="Clips appear here once production has rendered them.">
        {clips.length ? (
          <div className="grid gap-6">
            {clips.map((item) =>
              item.kind === "resolve" ? (
                <Resolve key={item.id} item={item} sizes="100vw" modeLabel="Fast" />
              ) : (
                <MotionMedia key={item.id} item={item} sizes="50vw" className="max-w-xl" />
              ),
            )}
          </div>
        ) : (
          <p className="text-sm text-faint">No clips in the manifest yet.</p>
        )}
      </Section>

      <Section title="Stage" note="The home page's hero, cycling the lab's Resolve clips (square here; production uses 21:9 and 9:16 cuts).">
        {clips.filter((item) => item.kind === "resolve").length ? (
          <div className="-mx-4 sm:-mx-6">
            <Stage
              shots={clips.filter((item) => item.kind === "resolve").map((item) => ({ id: item.id, wide: item, tall: item }))}
              modeLabel="Fast"
              saving={null}
              headline={<>The cheapest image you&apos;ll make today.</>}
              lede="Every image comes with a receipt."
              cta="Generate 4 free"
              starters={null}
            />
          </div>
        ) : (
          <p className="text-sm text-faint">No Resolve clips yet.</p>
        )}
      </Section>

      <Section title="How it's cheaper" note="The home page's scroll story, with the lab's Resolve clip for the filmstrip.">
        <HowItsCheaper
          resolve={clips.find((item) => item.filmstrip?.length) ?? null}
          pair={pair.length === 2 ? [pair[0], pair[1]] : null}
          still={stills[0]}
          models={[{ name: "SDXL 1.0", licence: "CreativeML OpenRAIL++-M" }]}
          costs={[
            { label: `${BRAND.name} Fast`, usd: 1.4, ours: true },
            { label: "Together AI", usd: 1.99, ours: false },
            { label: "Prodia", usd: 2.5, ours: false },
          ]}
        />
      </Section>

      <Section title="Feed">
        <Feed tabs={feed} />
      </Section>

      <Section title="ScrollStory" note="Pinned on tablet and up; stacked on phones. The filmstrip chapter reads its own scroll progress.">
        <ScrollStory
          label="How it works"
          aspect="1 / 1"
          chapters={stills.slice(4, 7).map((item, index) => ({
            id: item.id,
            kicker: `Chapter ${index + 1}`,
            title: ["Same models", "Smarter engines", "Same quality"][index],
            body: <p>{item.prompts[0]}</p>,
            media: (
              <div className="relative size-full">
                <Poster item={item} sizes="50vw" />
                <div className="absolute inset-x-0 bottom-0">
                  <ChapterMeter />
                </div>
              </div>
            ),
          }))}
        />
      </Section>
    </>
  );

  return (
    <main className="mx-auto w-full max-w-site px-4 py-12 sm:px-6">
      <h1 className="display text-5xl">Media lab</h1>
      <p className="mt-3 max-w-2xl text-muted">
        Every media component in every state, on real media. docs/frontend-rebuild-prompt.md, sections 17 and 18.
      </p>
      <div className="mt-6 flex flex-wrap items-center gap-2" role="radiogroup" aria-label="Motion state">
        {STATES.map((option) => (
          <Button
            key={option.id}
            size="sm"
            variant={option.id === state ? "primary" : "secondary"}
            role="radio"
            aria-checked={option.id === state}
            onClick={() => setState(option.id)}
          >
            {option.label}
          </Button>
        ))}
        <PauseMotion className="ml-4" />
      </div>
      {override ? <MotionPrefsOverride value={override}>{body}</MotionPrefsOverride> : body}
    </main>
  );
}

function ChapterMeter() {
  const progress = useChapterProgress();
  return progress ? (
    <div className="mt-3 h-1 bg-line">
      <m.div className="h-full origin-left bg-primary" style={{ scaleX: progress }} />
    </div>
  ) : null;
}
