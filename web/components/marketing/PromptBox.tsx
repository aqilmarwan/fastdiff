"use client";

/**
 * The home page's prompt box: a plain GET form to the studio, so it works
 * before any JavaScript arrives. An image is made the moment it lands
 * (`go=1`). Once clips are sold it gains an Image / Video switch
 * (docs/video-launch-prompt.md, 7.1): a clip opens the Video tab with the
 * prompt in place, never made unasked, and a visitor finds the sign-up wall
 * there with the prompt carried through.
 */

import { ArrowRight } from "lucide-react";
import { useState } from "react";

import { FOCUS_RING } from "@/components/ui";

type Kind = "image" | "video";

export function PromptBox({
  cta,
  video = false,
  placeholder,
  inputClassName,
  onTouch,
}: {
  /** The button for an image, e.g. "Generate 4 free". */
  cta: string;
  /** Whether clips are sold: shows the switch. */
  video?: boolean;
  /** The image placeholder; the video one is fixed. */
  placeholder: string;
  inputClassName: string;
  onTouch?: () => void;
}) {
  const [kind, setKind] = useState<Kind>("image");
  const clip = video && kind === "video";

  return (
    <form action="/studio" method="get" className="mt-8">
      {video ? (
        <div role="radiogroup" aria-label="What to make" className="mb-3 inline-flex border border-line bg-ink/60 p-0.5 backdrop-blur-sm">
          {(["image", "video"] as const).map((each) => (
            <label
              key={each}
              className={`cursor-pointer px-3 py-1.5 text-sm transition has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-link ${
                kind === each ? "bg-fg text-ink" : "text-muted hover:text-fg"
              }`}
            >
              <input type="radio" name="tab" value={each} checked={kind === each} onChange={() => setKind(each)} className="sr-only" />
              {each === "image" ? "Image" : "Video"}
            </label>
          ))}
        </div>
      ) : null}
      <div className="flex flex-col gap-3 sm:flex-row">
        {clip ? null : <input type="hidden" name="go" value="1" />}
        <label className="flex-1">
          <span className="sr-only">{clip ? "Describe a clip" : "Describe an image"}</span>
          <input
            name="prompt"
            required
            maxLength={2000}
            placeholder={clip ? "Describe a scene that moves…" : placeholder}
            onFocus={onTouch}
            onChange={onTouch}
            className={inputClassName}
          />
        </label>
        <button
          type="submit"
          className={`inline-flex h-14 items-center justify-center gap-2 bg-primary px-6 text-base font-semibold text-on-primary hover:brightness-110 ${FOCUS_RING}`}
        >
          {clip ? "Make a clip" : cta} <ArrowRight size={18} aria-hidden />
        </button>
      </div>
    </form>
  );
}
