"use client";

/**
 * The studio's video side (docs/video-launch-prompt.md, 7.3): the same rail,
 * canvas and prompt bar as images, in the same voice.
 *
 *   rail    mode (Quick or Cinema, priced per clip), format, a camera move,
 *           and an optional start image with the part of it to use;
 *   canvas  the clips, newest first, each in its honest state;
 *   bar     the prompt -- the scene, or with a start image, the motion -- and
 *           the button, priced and timed before it is pressed.
 */

import { ArrowUp, ImagePlus, Loader2, Upload, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button, FOCUS_RING, LinkButton, Price } from "@/components/ui";
import { microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd, formatSeconds } from "@/lib/pricing/format";
import { VIDEO_FORMAT_IDS, VIDEO_MODES, type VideoFormatId, type VideoModeId } from "@/lib/pricing/video";
import { CAMERA_PRESETS } from "@/lib/video/presets";

import { useWallet } from "../WalletContext";
import { ClipCard, wordsOf } from "./ClipCard";
import { StartImage, centredCrop, type Crop } from "./StartImage";
import { useVideoStudio, type Clip } from "./useVideoStudio";

/** A start image: one of the creator's own, or an upload that passed its checks. */
export type Start =
  | { kind: "library"; id: string; width: number; height: number; prompt: string }
  | { kind: "upload"; uploadId: string; width: number; height: number; previewUrl: string };

/** Starting points that describe a moving scene, not a still. */
const EXAMPLES = [
  "waves rolling onto a black sand beach at sunset, foam sliding over the sand, one continuous shot",
  "snow falling under a single streetlamp in an empty park at night, one continuous shot",
  "steam curling up from a bowl of ramen in a shaft of blue window light, one continuous shot",
  "a mint green vintage scooter on a wet cobblestone street at blue hour, light drizzle, one continuous shot",
];

/**
 * With a start image the prompt describes motion, not the scene: three ways in
 * that suit almost any picture (static at launch, decision in 7.3).
 */
const MOTIONS = [
  "subtle, natural motion: the light shifts slowly and small details drift in the air",
  "a breeze moves through the scene; leaves, fabric and hair sway gently",
  "the scene comes alive around a still frame: water ripples, steam rises, lights flicker",
];

/** The format an image already has: tall images make vertical clips. */
const formatFor = (start: Start | null): VideoFormatId => (start && start.height > start.width ? "9:16" : "16:9");

const legend = "mb-3 text-xs font-medium uppercase tracking-[0.12em] text-faint";

export function VideoStudio({
  handoff = null,
  initialPreset = null,
  initialPrompt = "",
}: {
  handoff?: { start: Start } | null;
  initialPreset?: string | null;
  initialPrompt?: string;
}) {
  const { wallet } = useWallet();
  const { clips, loaded, make, remove, upload, submitting, blocker, dismissBlocker } = useVideoStudio();
  const [modeId, setModeId] = useState<VideoModeId>("cinema");
  const [format, setFormat] = useState<VideoFormatId>(() => formatFor(handoff?.start ?? null));
  const [preset, setPreset] = useState<string | null>(initialPreset);
  const [prompt, setPrompt] = useState(initialPrompt || (handoff ? MOTIONS[0] : ""));
  const [start, setStart] = useState<Start | null>(handoff?.start ?? null);
  const [crop, setCrop] = useState<Crop | null>(() => (handoff ? centredCrop(handoff.start.width, handoff.start.height, formatFor(handoff.start)) : null));
  const [picking, setPicking] = useState(false);
  const promptRef = useRef<HTMLTextAreaElement>(null);

  // An image handed over by "Animate": it becomes the start image, in its own orientation.
  const [received, setReceived] = useState(handoff);
  if (handoff !== received) {
    setReceived(handoff);
    if (handoff) {
      const next = formatFor(handoff.start);
      // Animate is for the keeper: Cinema, and a motion to start from if the prompt is empty (7.5).
      setModeId("cinema");
      if (!prompt.trim()) setPrompt(MOTIONS[0]);
      setStart(handoff.start);
      setFormat(next);
      setCrop(centredCrop(handoff.start.width, handoff.start.height, next));
    }
  }

  // "/" focuses the prompt, as on the Image side, while this side is the one showing.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (event.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) && promptRef.current?.checkVisibility()) {
        event.preventDefault();
        promptRef.current.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const mode = VIDEO_MODES.find((each) => each.id === modeId)!;
  const cannotAfford = wallet.kind === "account" && wallet.balanceMicros < mode.priceMicros;

  // A new start image takes its own shape's format; either way the frame starts centred again.
  function chooseStart(next: Start | null) {
    const shape = next ? formatFor(next) : format;
    setStart(next);
    setFormat(shape);
    setCrop(next ? centredCrop(next.width, next.height, shape) : null);
  }
  function chooseFormat(next: VideoFormatId) {
    setFormat(next);
    setCrop(start ? centredCrop(start.width, start.height, next) : null);
  }

  function submit() {
    const text = prompt.trim();
    if (!text || submitting) return;
    void make({
      prompt: text,
      mode: modeId,
      format,
      preset,
      ...(start ? { image: start.kind === "library" ? { generationId: start.id } : { uploadId: start.uploadId } } : {}),
      ...(start && crop ? { crop } : {}),
    });
  }

  /** The same clip again, as it was asked for: its words, mode, format, camera, image and crop, on a new seed. */
  function again(clip: Clip) {
    void make({
      prompt: wordsOf(clip),
      mode: clip.mode,
      format: clip.format,
      preset: clip.preset,
      ...(clip.sourceId ? { image: { generationId: clip.sourceId } } : clip.uploadId ? { image: { uploadId: clip.uploadId } } : {}),
      ...(clip.crop ? { crop: clip.crop } : {}),
    });
  }

  if (wallet.kind === "visitor") {
    return (
      <div className="mx-auto max-w-xl px-5 py-24 text-center">
        <h1 className="display text-5xl sm:text-6xl">Make it move.</h1>
        <p className="mt-4 text-muted">
          Five-second clips from a prompt or from any image, priced from {formatClipUsd(microsToUsd(Math.min(...VIDEO_MODES.map((each) => each.priceMicros))))} a clip.
          Clips are for signed-in creators: sign up free, and your welcome credit covers your first ones.
        </p>
        {/* The prompt they typed comes with them, through sign-in and back. */}
        <LinkButton
          href={`/signin?${new URLSearchParams({ callbackUrl: `/studio?${new URLSearchParams({ tab: "video", ...(prompt.trim() ? { prompt: prompt.trim() } : {}) })}` })}`}
          variant="primary"
          size="lg"
          className="mt-8"
        >
          Sign up to make clips
        </LinkButton>
      </div>
    );
  }

  const label = cannotAfford
    ? "Top up to make a clip"
    : `Make clip · ${formatClipUsd(microsToUsd(mode.priceMicros))} · about ${formatSeconds(mode.renderSeconds)}`;

  return (
    <div className="lg:grid lg:h-full lg:grid-cols-[18rem_1fr]">
      <aside aria-label="Clip settings" className="space-y-7 border-b border-line bg-ink-2 p-5 lg:overflow-y-auto lg:border-r lg:border-b-0">
        <fieldset>
          <legend className={legend}>Mode</legend>
          <div className="space-y-2">
            {VIDEO_MODES.map((card) => {
              const active = card.id === modeId;
              return (
                <button
                  key={card.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setModeId(card.id)}
                  className={`block w-full border p-3 text-left transition ${FOCUS_RING} ${active ? "border-primary bg-primary/10" : "border-line hover:border-line-strong"}`}
                >
                  <span className="flex items-baseline justify-between gap-3">
                    <span className="font-semibold text-fg">{card.label}</span>
                    <Price usd={microsToUsd(card.priceMicros)} unit="clip" className="text-sm" />
                  </span>
                  <span className="mt-1 block text-xs leading-snug text-muted">{card.pitch}</span>
                  <span className="mt-1.5 block text-xs text-faint">
                    {card.model} · about {formatSeconds(card.renderSeconds)} a clip
                  </span>
                </button>
              );
            })}
          </div>
        </fieldset>

        <fieldset>
          <legend className={legend}>Start image</legend>
          {start ? (
            <div className="space-y-2">
              <StartImage
                src={start.kind === "library" ? `/api/images/${start.id}?w=512` : start.previewUrl}
                alt={start.kind === "library" ? start.prompt : "Your upload"}
                width={start.width}
                height={start.height}
                crop={crop}
                onCrop={setCrop}
              />
              <p className="text-xs text-muted">{crop ? "Drag the frame to choose the part to animate." : "The whole image is used."}</p>
              <Button size="sm" variant="ghost" onClick={() => chooseStart(null)}>
                <X size={14} aria-hidden /> Remove
              </Button>
            </div>
          ) : (
            <StartPicker onPick={chooseStart} upload={upload} open={picking} setOpen={setPicking} />
          )}
        </fieldset>

        <fieldset>
          <legend className={legend}>Format</legend>
          <div className="grid grid-cols-2 gap-1.5">
            {VIDEO_FORMAT_IDS.map((id) => (
              <button
                key={id}
                type="button"
                aria-pressed={id === format}
                onClick={() => chooseFormat(id)}
                className={`flex flex-col items-center gap-1.5 border py-2 text-xs transition ${FOCUS_RING} ${id === format ? "border-fg bg-panel-2 text-fg" : "border-line text-muted hover:border-line-strong"}`}
              >
                <span aria-hidden className="block h-4 border border-current" style={{ aspectRatio: id === "16:9" ? "16 / 9" : "9 / 16" }} />
                {id === "16:9" ? "16:9 landscape" : "9:16 vertical"}
              </button>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">Five silent seconds.</p>
        </fieldset>

        <fieldset>
          <legend className={legend}>Camera</legend>
          <div className="grid grid-cols-2 gap-1.5">
            {[{ id: null, name: "None", line: "The prompt decides" }, ...CAMERA_PRESETS].map((each) => (
              <button
                key={each.id ?? "none"}
                type="button"
                aria-pressed={each.id === preset}
                onClick={() => setPreset(each.id)}
                className={`flex flex-col justify-start border px-2.5 py-2 text-left transition ${FOCUS_RING} ${each.id === preset ? "border-fg bg-panel-2" : "border-line hover:border-line-strong"}`}
              >
                <span className="block text-sm text-fg">{each.name}</span>
                <span className="block text-xs leading-snug text-faint">{each.line}</span>
              </button>
            ))}
          </div>
        </fieldset>


        <p className="border-t border-line pt-4 text-xs leading-relaxed text-faint">
          {mode.model} · {mode.licence} · commercial use allowed
        </p>
      </aside>

      <section aria-label="Clips" className="flex min-h-[70vh] flex-col lg:min-h-0">
        <div className="flex-1 space-y-10 p-5 lg:overflow-y-auto">
          {blocker ? (
            <div role="alert" className="flex items-start justify-between gap-4 border border-line bg-panel p-4">
              <div className="text-sm">
                <p className="text-fg">{blocker.message}</p>
                {blocker.kind === "topup" ? (
                  <LinkButton href="/pricing" variant="primary" size="sm" className="mt-3">
                    Add credit
                  </LinkButton>
                ) : blocker.kind === "blocked" ? (
                  <LinkButton href="/acceptable-use" variant="ghost" size="sm" className="mt-3">
                    Acceptable use
                  </LinkButton>
                ) : null}
              </div>
              <button type="button" onClick={dismissBlocker} aria-label="Dismiss" className={`p-1 text-muted hover:text-fg ${FOCUS_RING}`}>
                <X size={16} aria-hidden />
              </button>
            </div>
          ) : null}

          {clips.length === 0 && loaded ? (
            <div className="mx-auto max-w-2xl py-16 text-center">
              <h1 className="display text-5xl sm:text-6xl">Make it move.</h1>
              <p className="mt-4 text-muted">Describe a scene, or start from one of your images. Every clip shows what it cost.</p>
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
          ) : (
            <div className="space-y-12">
              {clips.map((clip) => (
                <ClipCard key={clip.id} clip={clip} onAgain={() => again(clip)} onRemove={() => void remove(clip)} />
              ))}
            </div>
          )}
        </div>

        <form
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
          className="sticky bottom-0 border-t border-line bg-ink/95 p-4 backdrop-blur"
        >
          {start ? (
            <ul aria-label="Motion ideas" className="mb-3 flex flex-wrap gap-1.5">
              {MOTIONS.map((motion) => (
                <li key={motion}>
                  <button
                    type="button"
                    onClick={() => {
                      setPrompt(motion);
                      promptRef.current?.focus();
                    }}
                    className={`border border-line px-2.5 py-1 text-xs text-muted transition hover:border-line-strong hover:text-fg ${FOCUS_RING}`}
                  >
                    {motion.split(/[:;]/)[0]}
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
          {/* Phones: the prompt full width, the priced button beneath it, never squeezing it. */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <label className="flex-1">
              <span className="sr-only">{start ? "How it should move" : "The scene"}</span>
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
                placeholder={start ? "Describe the motion: what moves, and how the camera moves…" : "Describe the scene and what moves in it…"}
                className="w-full resize-none border border-control bg-ink-2 px-3 py-2.5 text-base text-fg placeholder:text-faint focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
              />
            </label>
            {cannotAfford ? (
              <LinkButton href="/pricing" variant="primary" size="lg">
                {label}
              </LinkButton>
            ) : (
              <Button type="submit" variant="primary" size="lg" disabled={!prompt.trim() || submitting}>
                {submitting ? <Loader2 size={16} className="animate-spin" aria-hidden /> : <ArrowUp size={16} aria-hidden />}
                {label}
              </Button>
            )}
          </div>
          <p className="mt-2 text-xs text-faint">
            Longer the first time, while the GPU wakes. You can leave: it lands in your library.
          </p>
        </form>
      </section>
    </div>
  );
}

/** Choose a start image: one of your recent ones, or an upload. */
function StartPicker({
  onPick,
  upload,
  open,
  setOpen,
}: {
  onPick: (start: Start) => void;
  upload: ReturnType<typeof useVideoStudio>["upload"];
  open: boolean;
  setOpen: (open: boolean) => void;
}) {
  const [images, setImages] = useState<{ id: string; prompt: string; width: number; height: number }[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open || images) return;
    void fetch("/api/studio/generations", { cache: "no-store" })
      .then((response) => (response.ok ? response.json() : { data: [] }))
      .then((body: { data: { id: string; prompt: string; width: number; height: number }[] }) => setImages(body.data));
  }, [open, images]);

  async function onFile(chosen: File | undefined) {
    if (!chosen) return;
    setBusy(true);
    setError(null);
    try {
      const uploaded = await upload(chosen);
      onPick({ kind: "upload", ...uploaded });
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "That image cannot be used.");
    } finally {
      setBusy(false);
      if (file.current) file.current.value = "";
    }
  }

  return (
    <div className="space-y-2">
      <p className="text-xs text-muted">Optional. Start from an image and describe how it moves.</p>
      <div className="grid grid-cols-2 gap-1.5">
        <Button size="sm" variant="secondary" onClick={() => setOpen(!open)} aria-expanded={open}>
          <ImagePlus size={14} aria-hidden /> Your images
        </Button>
        <Button size="sm" variant="secondary" onClick={() => file.current?.click()} disabled={busy}>
          {busy ? <Loader2 size={14} className="animate-spin" aria-hidden /> : <Upload size={14} aria-hidden />} Upload
        </Button>
      </div>
      <input ref={file} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(event) => void onFile(event.target.files?.[0])} />
      {error ? (
        <p role="alert" className="text-xs text-bad">
          {error}
        </p>
      ) : null}
      {open ? (
        images === null ? (
          <p className="text-xs text-faint">Loading your images…</p>
        ) : images.length === 0 ? (
          <p className="text-xs text-faint">No images yet. Make some on the Image tab, or upload one.</p>
        ) : (
          <ul className="grid max-h-72 grid-cols-3 gap-1.5 overflow-y-auto">
            {images.map((image) => (
              <li key={image.id}>
                <button
                  type="button"
                  onClick={() => {
                    onPick({ kind: "library", ...image });
                    setOpen(false);
                  }}
                  className={`block aspect-square w-full overflow-hidden bg-panel ${FOCUS_RING}`}
                  aria-label={`Start from: ${image.prompt}`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element -- owner-scoped thumbnail route */}
                  <img src={`/api/images/${image.id}?w=256`} alt="" loading="lazy" className="size-full object-cover" />
                </button>
              </li>
            ))}
          </ul>
        )
      ) : null}
    </div>
  );
}
