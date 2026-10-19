"use client";

import { ArrowUp, Clapperboard, Download, Expand, Loader2, Repeat2, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button, FOCUS_RING, LinkButton, Price, Receipt } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { UPSCALE_PRICE_MICROS, modeById, microsToUsd, type ModeId } from "@/lib/pricing/config";
import { formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";
import { savingForImage } from "@/lib/pricing/compare";
import type { ModeCard } from "@/lib/studio/modes";

import { CopyAsCode } from "./CopyAsCode";
import { Resolve } from "@/components/media";
import { ASPECTS, type AspectId } from "@/lib/aspects";
import type { MediaItem } from "@/lib/media";

import { ImageTile } from "./ImageTile";
import { useStudio, isSettled, type Batch, type Job } from "./useStudio";
import { BlockerNotice, SignupWall } from "./Walls";
import { useWallet } from "./WalletContext";

const BATCH_SIZES = [1, 2, 4, 8] as const;
const DEFAULT_GUIDANCE = 6.5;

/**
 * Starting points for the blank prompt, each naming a subject and a light or
 * lens treatment -- what separates an SDXL prompt that renders well from one
 * that renders mush.
 */
const EXAMPLES = [
  "a lighthouse at dusk, dramatic sky, long exposure",
  "a snow leopard in falling snow, telephoto, shallow depth of field",
  "a brutalist concrete library at dawn, fog, wide angle",
  "still life with citrus and cut glass, studio lighting, film grain",
  "a rain-slicked night market, neon reflections, 35mm, bokeh",
];


export function Studio({
  modes,
  initialPrompt = "",
  autoGenerate = false,
  showcase = [],
  onAnimate,
}: {
  modes: ModeCard[];
  initialPrompt?: string;
  autoGenerate?: boolean;
  /** Resolve clips for the empty state (section 18.5 H); none until rendered. */
  showcase?: MediaItem[];
  /** Hands an image to the Video tab as its start image; absent where video is not on offer. */
  onAnimate?: (job: Job) => void;
}) {
  const [reel, setReel] = useState(0);
  const { wallet } = useWallet();
  const { batches, generate, upscale, submitting, blocker, dismissBlocker } = useStudio();

  const visitor = wallet.kind === "visitor";
  const [prompt, setPrompt] = useState(initialPrompt);
  const [modeId, setModeId] = useState<ModeId>("fast");
  const [n, setN] = useState<number>(() =>
    wallet.kind === "visitor" ? Math.max(1, Math.min(4, wallet.freeRemaining)) : 4,
  );
  const [aspect, setAspect] = useState<AspectId>("1:1");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [guidance, setGuidance] = useState(DEFAULT_GUIDANCE);
  const [seed, setSeed] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const promptRef = useRef<HTMLTextAreaElement>(null);

  const mode = modes.find((m) => m.id === modeId)!;
  // A shape the chosen mode's engine does not serve falls back to square.
  const shape: AspectId = mode.aspects.includes(aspect) ? aspect : "1:1";
  const totalMicros = mode.priceMicros * n;

  const outOfFree = visitor && wallet.freeRemaining === 0;
  const tooManyForFree = visitor && n > wallet.freeRemaining;
  const cannotAfford = wallet.kind === "account" && wallet.balanceMicros < totalMicros;
  const canUpscale = wallet.kind === "account" && wallet.balanceMicros >= UPSCALE_PRICE_MICROS;

  const jobs = useMemo(() => batches.flatMap((batch) => batch.jobs), [batches]);
  const latestImage = jobs.find((job) => job.status === "succeeded" && job.imageUrl);
  const selected = jobs.find((job) => job.id === selectedId) ?? null;

  // Follow the newest image until the person picks one themselves.
  const [followLatest, setFollowLatest] = useState(true);
  const shown = followLatest ? (latestImage ?? null) : selected;

  function submit(override?: Partial<{ prompt: string; seed: number }>) {
    const text = (override?.prompt ?? prompt).trim();
    if (!text || submitting) return;
    setFollowLatest(true);
    void generate({ prompt: text, mode: modeId, n, aspect: shape, negativePrompt, guidance, seed: override?.seed ?? seed });
  }

  // Arrived from the home page's prompt box: make it straight away.
  const started = useRef(false);
  useEffect(() => {
    if (autoGenerate && initialPrompt && !started.current) {
      started.current = true;
      submit();
    }
    // Once, on arrival.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // "/" focuses the prompt from anywhere, the shortcut every creative tool has.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      // Not while this side is a hidden tab: the other side's own "/" is listening.
      if (event.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) && promptRef.current?.checkVisibility()) {
        event.preventDefault();
        promptRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const generateLabel = visitor
    ? outOfFree
      ? "Sign up to keep going"
      : `Generate ${n} · Free`
    : `Generate ${n} · ${formatUsd(microsToUsd(totalMicros))}`;

  return (
    <div className="lg:grid lg:h-full lg:grid-cols-[18rem_1fr] xl:grid-cols-[18rem_1fr_24rem]">
      {/* ------------------------------------------------------------ rail */}
      <aside aria-label="Settings" className="space-y-7 border-b border-line bg-ink-2 p-5 lg:overflow-y-auto lg:border-r lg:border-b-0">
        <fieldset>
          <legend className="mb-3 text-xs font-medium uppercase tracking-[0.12em] text-faint">Mode</legend>
          <div className="space-y-2">
            {modes.map((card) => {
              const active = card.id === modeId;
              return (
                <button
                  key={card.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setModeId(card.id)}
                  className={`block w-full border p-3 text-left transition ${FOCUS_RING} ${
                    active ? "border-primary bg-primary/10" : "border-line hover:border-line-strong"
                  }`}
                >
                  <span className="flex items-baseline justify-between gap-3">
                    <span className="font-semibold text-fg">{card.label}</span>
                    <Price usd={microsToUsd(card.priceMicros)} className="text-sm" />
                  </span>
                  <span className="mt-1 block text-xs leading-snug text-muted">{card.pitch}</span>
                  {card.seconds ? (
                    <span className="mt-1.5 block text-xs text-faint">About {formatSeconds(card.seconds)} an image</span>
                  ) : null}
                </button>
              );
            })}
          </div>
        </fieldset>

        <fieldset>
          <legend className="mb-3 text-xs font-medium uppercase tracking-[0.12em] text-faint">Images</legend>
          <div className="grid grid-cols-4 gap-1.5">
            {BATCH_SIZES.map((size) => (
              <button
                key={size}
                type="button"
                aria-pressed={size === n}
                onClick={() => setN(size)}
                className={`border py-2 text-sm tabular-nums transition ${FOCUS_RING} ${
                  size === n ? "border-fg bg-panel-2 text-fg" : "border-line text-muted hover:border-line-strong"
                }`}
              >
                {size}
              </button>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">
            {visitor
              ? `${wallet.freeRemaining} of ${wallet.freeDaily} free images left today.`
              : `${formatUsd(microsToUsd(totalMicros))} for ${n}. More tries, better picks.`}
          </p>
        </fieldset>

        <fieldset>
          <legend className="mb-3 text-xs font-medium uppercase tracking-[0.12em] text-faint">Shape</legend>
          <div className="grid grid-cols-4 gap-1.5">
            {ASPECTS.map((option) => {
              const served = mode.aspects.includes(option.id);
              return (
                <button
                  key={option.id}
                  type="button"
                  aria-pressed={option.id === shape}
                  disabled={!served}
                  title={served ? `${option.label}, ${option.width}x${option.height}` : `${option.label}: coming soon for ${mode.label}`}
                  onClick={() => setAspect(option.id)}
                  className={`flex flex-col items-center gap-1.5 border py-2 text-xs transition ${FOCUS_RING} ${
                    option.id === shape
                      ? "border-fg bg-panel-2 text-fg"
                      : served
                        ? "border-line text-muted hover:border-line-strong"
                        : "cursor-not-allowed border-line text-faint opacity-50"
                  }`}
                >
                  <span
                    aria-hidden
                    className="block h-3.5 border border-current"
                    style={{ aspectRatio: `${option.width} / ${option.height}`, maxWidth: "1.75rem" }}
                  />
                  {option.id}
                </button>
              );
            })}
          </div>
        </fieldset>

        <details className="group">
          <summary className={`cursor-pointer text-xs font-medium uppercase tracking-[0.12em] text-faint ${FOCUS_RING}`}>
            Advanced
          </summary>
          <div className="mt-4 space-y-4 text-sm">
            {mode.promptOnly ? (
              <p className="text-xs leading-relaxed text-muted">
                {`${mode.label} follows the prompt alone: it takes no “avoid” list and no prompt strength.`}
              </p>
            ) : (
              <>
                <label className="block">
                  <span className="text-xs text-muted">Avoid</span>
                  <textarea
                    value={negativePrompt}
                    onChange={(event) => setNegativePrompt(event.target.value)}
                    rows={2}
                    maxLength={2000}
                    placeholder="blurry, watermark"
                    className="mt-1.5 w-full border border-control bg-ink px-2.5 py-2 text-sm text-fg placeholder:text-faint focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
                  />
                </label>
                <label className="block">
                  <span className="flex justify-between text-xs text-muted">
                    Prompt strength <span className="font-mono tabular-nums text-fg">{guidance.toFixed(1)}</span>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={20}
                    step={0.5}
                    value={guidance}
                    onChange={(event) => setGuidance(Number(event.target.value))}
                    className="mt-2 w-full accent-primary"
                  />
                </label>
              </>
            )}
            <label className="block">
              <span className="text-xs text-muted">Seed (0 picks a new one each time)</span>
              <input
                type="number"
                min={0}
                value={seed}
                onChange={(event) => setSeed(Math.max(0, Number(event.target.value) || 0))}
                className="mt-1.5 w-full border border-control bg-ink px-2.5 py-2 font-mono text-sm text-fg focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
              />
            </label>
          </div>
        </details>

        <p className="border-t border-line pt-4 text-xs leading-relaxed text-faint">
          {mode.base}
          {mode.licence ? (
            <>
              {" · "}
              <a href={mode.licence.url} target="_blank" rel="noreferrer" className={`underline underline-offset-2 hover:text-muted ${FOCUS_RING}`}>
                {mode.licence.name}
              </a>
            </>
          ) : null}
          {" · "}commercial use allowed
        </p>
      </aside>

      {/* ---------------------------------------------------------- canvas */}
      <section aria-label="Canvas" className="flex min-h-[70vh] flex-col lg:min-h-0">
        <div className="flex-1 space-y-8 p-5 lg:overflow-y-auto">
          {blocker ? <BlockerNotice blocker={blocker} onDismiss={dismissBlocker} /> : null}
          {/* "Keep these" once there is something to keep (docs/frontend-rebuild-prompt.md,
              8.3): not while the free batch is still forming, which would push the payoff
              down the page; straight away for a visitor who used today's allowance earlier. */}
          {outOfFree && !blocker && (batches.length === 0 || latestImage) ? <SignupWall /> : null}

          {batches.length === 0 && !outOfFree ? (
            <div className="mx-auto max-w-2xl py-16 text-center">
              {showcase.length > 0 ? (
                // Section 8.2: a real generation resolving at real speed, its
                // receipt printing -- what pressing Generate does, before you do.
                <div className="mx-auto mb-10 max-w-sm">
                  <Resolve
                    key={showcase[reel % showcase.length].id}
                    item={showcase[reel % showcase.length]}
                    sizes="24rem"
                    modeLabel={modeById(showcase[reel % showcase.length].mode)?.label ?? ""}
                    onCycleEnd={showcase.length > 1 ? () => setReel((n) => n + 1) : undefined}
                  />
                </div>
              ) : null}
              <h1 className="display text-5xl sm:text-6xl">What will you make?</h1>
              <p className="mt-4 text-muted">
                Describe it below. Every image shows what it cost{visitor ? ", and your first batch is free" : ""}.
              </p>
              <ul aria-label="Example prompts" className="mt-8 flex flex-wrap justify-center gap-2">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <button
                      type="button"
                      onClick={() => {
                        setPrompt(example);
                        promptRef.current?.focus();
                      }}
                      className={`border border-line px-3 py-1.5 text-sm text-muted transition hover:border-line-strong hover:text-fg ${FOCUS_RING}`}
                    >
                      {example.split(",")[0]}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {batches.map((batch) => (
            <BatchView
              key={batch.key}
              batch={batch}
              selectedId={shown?.id ?? null}
              onSelect={(id) => {
                setFollowLatest(false);
                setSelectedId(id);
              }}
            />
          ))}
        </div>

        {/* The prompt bar: the one primary action, priced before you press it. */}
        <form
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
          className="sticky bottom-0 border-t border-line bg-ink/95 p-4 backdrop-blur"
        >
          <div className="flex items-end gap-3">
            <label className="flex-1">
              <span className="sr-only">Prompt</span>
              <textarea
                ref={promptRef}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    submit();
                  }
                }}
                rows={2}
                maxLength={2000}
                placeholder="Describe an image…"
                className="w-full resize-none border border-control bg-ink-2 px-3 py-2.5 text-base text-fg placeholder:text-faint focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
              />
            </label>
            {outOfFree ? (
              <LinkButton href="/signin?callbackUrl=/studio" variant="primary" size="lg">
                {generateLabel}
              </LinkButton>
            ) : cannotAfford ? (
              <LinkButton href="/pricing" variant="primary" size="lg">
                Top up to generate
              </LinkButton>
            ) : (
              <Button type="submit" variant="primary" size="lg" disabled={!prompt.trim() || submitting || tooManyForFree}>
                {submitting ? <Loader2 size={16} className="animate-spin" aria-hidden /> : <ArrowUp size={16} aria-hidden />}
                {generateLabel}
              </Button>
            )}
          </div>
          <p className="mt-2 text-xs text-faint">
            {outOfFree
              ? "That's today's free images. Sign up and they come with you, plus 100 more."
              : tooManyForFree
                ? `Only ${wallet.freeRemaining} free left today. Pick ${wallet.freeRemaining === 1 ? "1 image" : `${wallet.freeRemaining} or fewer`}, or sign up for more.`
                : "Enter to generate · Shift+Enter for a new line · / to focus"}
          </p>
        </form>
      </section>

      {/* ---------------------------------------------------------- detail */}
      {/* Docked on wide screens, where following the newest image costs
          nothing. On narrow ones it is a full-screen sheet, so it opens only
          when someone taps an image -- popping up after every batch would
          cover the batch they just made. */}
      {shown ? (
        <Detail
          job={shown}
          variant="column"
          visitor={visitor}
          variantId={modeById(shown.mode ?? modeId)?.variantId ?? mode.variantId}
          onVariations={() => submit({ prompt: shown.prompt, seed: 0 })}
          canGenerate={!outOfFree && !cannotAfford && !submitting}
          onUpscale={() => void upscale(shown)}
          canUpscale={canUpscale}
          onAnimate={onAnimate && !visitor ? () => onAnimate(shown) : undefined}
        />
      ) : (
        <aside className="hidden border-l border-line p-6 xl:block">
          <p className="text-sm text-faint">Your image and its receipt will appear here.</p>
        </aside>
      )}
      {selected && !followLatest ? (
        <Detail
          job={selected}
          variant="sheet"
          visitor={visitor}
          variantId={modeById(selected.mode ?? modeId)?.variantId ?? mode.variantId}
          onClose={() => setSelectedId(null)}
          onVariations={() => {
            setSelectedId(null);
            submit({ prompt: selected.prompt, seed: 0 });
          }}
          canGenerate={!outOfFree && !cannotAfford && !submitting}
          onUpscale={() => {
            setSelectedId(null);
            void upscale(selected);
          }}
          canUpscale={canUpscale}
          onAnimate={
            onAnimate && !visitor
              ? () => {
                  setSelectedId(null);
                  onAnimate(selected);
                }
              : undefined
          }
        />
      ) : null}
    </div>
  );
}

function BatchView({
  batch,
  selectedId,
  onSelect,
}: {
  batch: Batch;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const settled = batch.jobs.every(isSettled);
  const made = batch.jobs.filter((job) => job.status === "succeeded");
  const paid = made.reduce((sum, job) => sum + job.priceMicros, 0);
  const seconds = made.reduce((sum, job) => sum + (job.metrics?.latencyMs.total ?? 0) / 1000, 0);
  const label = batch.mode ? (modeById(batch.mode)?.label ?? batch.mode) : "Upscale 2x";
  // Wide shapes get fewer, larger columns; a 21:9 tile four across is a sliver.
  const wide = (batch.jobs[0]?.width ?? 1) / (batch.jobs[0]?.height ?? 1) >= 1.5;
  const columns =
    batch.jobs.length === 1
      ? "grid-cols-1 max-w-md"
      : wide || batch.jobs.length === 2
        ? "grid-cols-1 md:grid-cols-2"
        : "grid-cols-2 md:grid-cols-4";

  return (
    <article aria-label={`Batch: ${batch.prompt}`}>
      <header className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="min-w-0 flex-1 truncate text-sm text-fg">{batch.prompt}</p>
        <p className="text-xs tabular-nums text-muted">
          {label}
          {settled && made.length > 0 ? (
            <>
              {" · "}
              {made.length} {made.length === 1 ? "image" : "images"} · {formatSeconds(seconds)} rendering
              {" · "}
              {paid > 0 ? <Price usd={microsToUsd(paid)} /> : <span className="text-price">free</span>}
            </>
          ) : null}
        </p>
      </header>
      <div className={`grid gap-2 ${columns}`}>
        {batch.jobs.map((job) => (
          <ImageTile
            key={job.id}
            job={job}
            startedAt={batch.startedAt}
            selected={job.id === selectedId}
            onSelect={() => onSelect(job.id)}
          />
        ))}
      </div>
    </article>
  );
}

function Detail({
  job,
  variant,
  visitor,
  variantId,
  onClose,
  onVariations,
  canGenerate,
  onUpscale,
  canUpscale,
  onAnimate,
}: {
  job: Job;
  variant: "column" | "sheet";
  visitor: boolean;
  variantId: string;
  onClose?: () => void;
  onVariations: () => void;
  canGenerate: boolean;
  onUpscale: () => void;
  canUpscale: boolean;
  onAnimate?: () => void;
}) {
  const mode = job.mode ? modeById(job.mode) : undefined;
  const upscaled = Boolean(job.sourceId);
  const saving = savingForImage(job.mode, job.steps, job.priceMicros);
  const seconds = (job.metrics?.latencyMs.total ?? 0) / 1000;
  // A free image's useful footnote is what it would have cost on a plan.
  const planSaving = mode ? savingForImage(mode.id, mode.steps, mode.priceMicros) : null;

  return (
    <aside
      aria-label="Selected image"
      className={
        variant === "column"
          ? "hidden overflow-y-auto border-l border-line p-5 xl:block"
          : "fixed inset-0 z-50 overflow-y-auto bg-ink p-5 xl:hidden"
      }
    >
      {variant === "sheet" ? (
        <div className="mb-4 flex items-center justify-between">
          <p className="text-sm text-muted">Image</p>
          <button type="button" onClick={onClose} aria-label="Close" className={`p-1 text-muted hover:text-fg ${FOCUS_RING}`}>
            <X size={18} aria-hidden />
          </button>
        </div>
      ) : null}

      {job.imageUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={job.imageUrl}
          alt={job.prompt}
          className="w-full bg-panel object-cover"
          style={{ aspectRatio: `${job.width} / ${job.height}` }}
        />
      ) : null}

      <div className="mt-3 grid grid-cols-2 gap-2">
        <a
          href={job.imageUrl ?? undefined}
          download={`${BRAND.name.toLowerCase()}-${job.id.slice(0, 8)}.png`}
          className={`inline-flex items-center justify-center gap-2 border border-line px-3 py-2 text-sm text-fg hover:border-line-strong hover:bg-panel-2 ${FOCUS_RING}`}
        >
          <Download size={15} aria-hidden /> Download
        </a>
        <Button onClick={onVariations} disabled={!canGenerate}>
          <Repeat2 size={15} aria-hidden /> Variations
        </Button>
        {/* Upscale 2x (decision 23): its price on the button, paid from credit, so a visitor is offered a sign-up instead. */}
        {upscaled || job.status !== "succeeded" ? null : visitor ? (
          <LinkButton href="/signin?callbackUrl=/studio" variant="secondary" className="col-span-2">
            <Expand size={15} aria-hidden /> Sign up to upscale 2x
          </LinkButton>
        ) : (
          <Button onClick={onUpscale} disabled={!canUpscale} className="col-span-2">
            <Expand size={15} aria-hidden /> Upscale 2x · {formatUsd(microsToUsd(UPSCALE_PRICE_MICROS))}
          </Button>
        )}
        {onAnimate && job.status === "succeeded" ? (
          <Button onClick={onAnimate} variant="secondary" className="col-span-2">
            <Clapperboard size={15} aria-hidden /> Animate
          </Button>
        ) : null}
      </div>

      {/* Keyed on the job, so each new image's receipt prints rather than swapping in place. */}
      <div key={job.id} className="mt-5 animate-print">
        <Receipt
          paidUsd={microsToUsd(job.priceMicros)}
          seconds={seconds}
          images={1}
          saving={saving}
          lines={upscaled ? [{ label: "Made by", value: "Upscale 2x" }] : [{ label: "Mode", value: mode?.label ?? "Custom" }]}
          note={
            job.priceMicros === 0 ? (
              <>
                Free today.{" "}
                {mode ? (
                  <>
                    On a plan it is {formatUsd(microsToUsd(mode.priceMicros))}
                    {planSaving ? `, ${formatPercent(planSaving.fraction)} under the cheapest price we found elsewhere` : ""}.
                  </>
                ) : null}
              </>
            ) : undefined
          }
        />
      </div>

      {visitor ? (
        <p className="mt-4 text-sm text-muted">
          <Link href="/signin?callbackUrl=/studio" className={`text-link underline underline-offset-4 ${FOCUS_RING}`}>
            Sign up
          </Link>{" "}
          to keep this image in your library.
        </p>
      ) : null}

      <details className="mt-5 border-t border-line pt-4 text-sm">
        <summary className={`cursor-pointer text-muted hover:text-fg ${FOCUS_RING}`}>Details</summary>
        <dl className="mt-3 space-y-1.5 text-xs">
          {(upscaled
            ? [
                ["Engine", "Real-ESRGAN x2plus"],
                ["Size", `${job.width} × ${job.height}`],
                ["Super-resolution", job.metrics ? formatSeconds(job.metrics.latencyMs.denoise / 1000) : "n/a"],
                ["GPU time", job.metrics ? formatSeconds(job.metrics.latencyMs.total / 1000) : "n/a"],
              ]
            : [
                ["Engine", variantId],
                ["Steps", String(job.steps)],
                ["Seed", String(job.seed)],
                ["Denoise", job.metrics ? formatSeconds(job.metrics.latencyMs.denoise / 1000) : "n/a"],
                ["Decode", job.metrics ? formatSeconds(job.metrics.latencyMs.vaeDecode / 1000) : "n/a"],
                ["Throughput", job.metrics ? `${job.metrics.throughputStepsPerSec.toFixed(1)} steps/s` : "n/a"],
                ["Peak VRAM", job.metrics ? `${job.metrics.vramPeakGB.toFixed(1)} GB` : "n/a"],
              ]
          ).map(([label, value]) => (
            <div key={label} className="flex justify-between gap-4">
              <dt className="text-faint">{label}</dt>
              <dd className="font-mono tabular-nums text-fg">{value}</dd>
            </div>
          ))}
        </dl>
      </details>

      {/* The public API generates; it does not upscale (yet), so an upscale has no snippet to copy. */}
      {upscaled ? null : (
        <div className="mt-5">
          <p className="mb-2 text-xs font-medium uppercase tracking-[0.12em] text-faint">Make it with the API</p>
          <CopyAsCode job={job} variantId={variantId} />
        </div>
      )}
    </aside>
  );
}
