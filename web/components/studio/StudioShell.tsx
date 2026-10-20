"use client";

/**
 * The studio's two sides, Image and Video, as tabs over one composer frame
 * (docs/video-launch-prompt.md, 7.3).
 *
 * Both stay mounted, so a batch still rendering on one side keeps rendering
 * while you work on the other, and the prompt you were typing is where you left
 * it. The tab is in the URL (`?tab=video`) for links and reloads, written with
 * replaceState so switching is instant and leaves no history to walk back
 * through. "Animate" on an image hands it to the video side as its start image.
 */

import { Clapperboard, Image as ImageIcon } from "lucide-react";
import { useState, type ComponentProps } from "react";

import { FOCUS_RING } from "@/components/ui";

import { Studio } from "./Studio";
import { VideoStudio, type Start } from "./video/VideoStudio";

type Tab = "image" | "video";

export function StudioShell({
  image,
  video,
  initialTab = "image",
  initialStart = null,
  initialPreset = null,
  initialVideoPrompt = "",
}: {
  image: Omit<ComponentProps<typeof Studio>, "onAnimate">;
  /** Whether the Video tab is shown at all (the rollout, decision 8 and 25). */
  video: boolean;
  initialTab?: Tab;
  initialStart?: Start | null;
  /** A camera move chosen on /video ("Use push in"). */
  initialPreset?: string | null;
  /** A clip's prompt from the home page's prompt box, in place and not yet made. */
  initialVideoPrompt?: string;
}) {
  const [tab, setTab] = useState<Tab>(video ? initialTab : "image");
  // A start image handed over by "Animate"; a new object each time, so the same image twice still lands.
  const [handoff, setHandoff] = useState<{ start: Start } | null>(initialStart ? { start: initialStart } : null);

  function show(next: Tab) {
    setTab(next);
    const url = new URL(window.location.href);
    if (next === "video") url.searchParams.set("tab", "video");
    else url.searchParams.delete("tab");
    url.searchParams.delete("image");
    url.searchParams.delete("preset");
    url.searchParams.delete("prompt");
    url.searchParams.delete("go");
    window.history.replaceState(window.history.state, "", url);
  }

  if (!video) {
    return (
      <div className="lg:h-[calc(100dvh-3.5rem)]">
        <Studio {...image} />
      </div>
    );
  }

  return (
    <div className="flex flex-col lg:h-[calc(100dvh-3.5rem)]">
      <div role="tablist" aria-label="Studio" className="flex shrink-0 gap-1 border-b border-line bg-ink-2 px-3">
        {(
          [
            ["image", "Image", ImageIcon],
            ["video", "Video", Clapperboard],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            id={`studio-tab-${id}`}
            type="button"
            role="tab"
            aria-selected={tab === id}
            aria-controls={`studio-panel-${id}`}
            tabIndex={tab === id ? 0 : -1}
            onClick={() => show(id)}
            onKeyDown={(event) => {
              if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
                event.preventDefault();
                const next = id === "image" ? "video" : "image";
                show(next);
                document.getElementById(`studio-tab-${next}`)?.focus();
              }
            }}
            className={`-mb-px inline-flex items-center gap-2 border-b-2 px-3 py-2.5 text-sm transition ${FOCUS_RING} ${
              tab === id ? "border-fg text-fg" : "border-transparent text-muted hover:text-fg"
            }`}
          >
            <Icon size={15} aria-hidden /> {label}
          </button>
        ))}
      </div>
      <div id="studio-panel-image" role="tabpanel" aria-labelledby="studio-tab-image" hidden={tab !== "image"} className="lg:min-h-0 lg:flex-1">
        <Studio
          {...image}
          onAnimate={(job) => {
            setHandoff({ start: { kind: "library", id: job.id, width: job.width, height: job.height, prompt: job.prompt } });
            show("video");
          }}
        />
      </div>
      <div id="studio-panel-video" role="tabpanel" aria-labelledby="studio-tab-video" hidden={tab !== "video"} className="lg:min-h-0 lg:flex-1">
        <VideoStudio handoff={handoff} initialPreset={initialPreset} initialPrompt={initialVideoPrompt} />
      </div>
    </div>
  );
}
