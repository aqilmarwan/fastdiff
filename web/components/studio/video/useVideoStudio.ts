"use client";

/**
 * The video side of the studio (docs/video-launch-prompt.md, 7.3): make a clip,
 * follow it until it lands, and upload a start image.
 *
 * Clips render on the GPU's own time, so nothing here holds a connection open:
 * a clip is queued, then polled -- every two seconds while it is young, every
 * five after -- until it settles. The creator's recent clips load on arrival,
 * so one still rendering when the page was left is picked up again.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import type { VideoFormatId, VideoModeId } from "@/lib/pricing/video";

import { useWallet } from "../WalletContext";

export type Clip = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  mode: VideoModeId;
  model: string | null;
  task: "t2v" | "i2v";
  format: VideoFormatId;
  width: number;
  height: number;
  frames: number;
  fps: number;
  seconds: number | null;
  prompt: string;
  preset: string | null;
  seed: number;
  priceMicros: number;
  sourceId: string | null;
  uploadId: string | null;
  crop: { x: number; y: number; width: number; height: number } | null;
  video: { url: string; expiresAt: string } | null;
  poster: { url: string; expiresAt: string } | null;
  metrics: { cold: boolean; coldStartSeconds: number; gpuSeconds: number; renderSeconds: number } | null;
  error: string | null;
  estimate: { renderSeconds: number; coldStartSeconds: number } | null;
  createdAt: string;
  startedAt: string | null;
  completedAt: string | null;
};

export type ClipRequest = {
  prompt: string;
  mode: VideoModeId;
  format: VideoFormatId;
  preset: string | null;
  seed?: number;
  image?: { generationId: string } | { uploadId: string };
  crop?: { x: number; y: number; width: number; height: number };
};

/** Why the last clip did not start, in terms the composer can act on. */
export type VideoBlocker = { kind: "topup" | "limit" | "blocked" | "paused" | "error"; message: string };

export type UploadedImage = { uploadId: string; width: number; height: number; previewUrl: string };

const SETTLED = new Set(["succeeded", "failed", "canceled"]);
export const clipSettled = (clip: Clip) => SETTLED.has(clip.status);

function blockerFor(code: string | undefined, message: string): VideoBlocker {
  if (code === "insufficient_credit") return { kind: "topup", message };
  if (code === "free_limit_reached" || code === "parallel_limit_reached") return { kind: "limit", message };
  if (code === "content_blocked") return { kind: "blocked", message };
  if (code === "unavailable") return { kind: "paused", message };
  return { kind: "error", message };
}

export function useVideoStudio() {
  const { setWallet } = useWallet();
  const [clips, setClips] = useState<Clip[]>([]);
  // Whether the saved clips have arrived: until then the canvas shows nothing, not an empty state.
  const [loaded, setLoaded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [blocker, setBlocker] = useState<VideoBlocker | null>(null);
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>());

  useEffect(() => {
    const live = timers.current;
    return () => live.forEach(clearTimeout);
  }, []);

  const replace = useCallback((clip: Clip) => {
    setClips((current) => current.map((each) => (each.id === clip.id ? clip : each)));
  }, []);

  /** Follow one clip until it settles. Half an hour is a ceiling; its own deadline settles it long before. */
  const follow = useCallback(
    (id: string) => {
      const started = Date.now();
      const tick = () => {
        const young = Date.now() - started < 2 * 60_000;
        const timer = setTimeout(async () => {
          timers.current.delete(timer);
          try {
            const response = await fetch(`/api/studio/videos/${id}`, { cache: "no-store" });
            if (response.ok) {
              const clip = (await response.json()) as Clip;
              replace(clip);
              if (clipSettled(clip)) return;
            } else if (response.status === 404) {
              return;
            }
          } catch {
            // A blip; try again on the next tick.
          }
          if (Date.now() - started < 30 * 60_000) tick();
        }, young ? 2000 : 5000);
        timers.current.add(timer);
      };
      tick();
    },
    [replace],
  );

  // Recent clips, and any still in flight, on arrival.
  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const response = await fetch("/api/studio/videos?limit=12", { cache: "no-store" });
        if (!response.ok || !alive) return;
        const { data } = (await response.json()) as { data: Clip[] };
        // A clip made while the list was loading stays, above the saved ones.
        setClips((current) => [...current, ...data.filter((clip) => !current.some((each) => each.id === clip.id))]);
        data.filter((clip) => !clipSettled(clip)).forEach((clip) => follow(clip.id));
      } catch {
        // Nothing to show is fine; making a clip still works.
      } finally {
        if (alive) setLoaded(true);
      }
    })();
    return () => {
      alive = false;
    };
  }, [follow]);

  const make = useCallback(
    async (request: ClipRequest): Promise<boolean> => {
      setSubmitting(true);
      setBlocker(null);
      try {
        const response = await fetch("/api/studio/videos", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request),
        });
        const body = await response.json();
        if (response.status === 202) {
          setClips((current) => [body.data as Clip, ...current]);
          setWallet(body.wallet);
          follow(body.data.id);
          return true;
        }
        setBlocker(blockerFor(body.error?.code, body.error?.message ?? "That did not work. Try again in a moment."));
      } catch {
        setBlocker({ kind: "error", message: "Could not reach the studio. Check your connection and try again." });
      } finally {
        setSubmitting(false);
      }
      return false;
    },
    [follow, setWallet],
  );

  const remove = useCallback(async (clip: Clip) => {
    const response = await fetch(`/api/studio/videos/${clip.id}`, { method: "DELETE" });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      setBlocker({ kind: "error", message: body.error?.message ?? "Could not remove that clip." });
      return;
    }
    const body = await response.json();
    if (body.deleted) setClips((current) => current.filter((each) => each.id !== clip.id));
    else setClips((current) => current.map((each) => (each.id === clip.id ? (body as Clip) : each)));
  }, []);

  /** Send an image straight to storage, then have it checked. Throws with the reason when refused. */
  const upload = useCallback(async (file: File): Promise<UploadedImage> => {
    const begun = await fetch("/api/studio/uploads", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contentType: file.type }),
    });
    const created = await begun.json();
    if (!begun.ok) throw new Error(created.error?.message ?? "Uploads are not available right now.");
    const put = await fetch(created.uploadUrl, { method: "PUT", body: file, headers: { "Content-Type": file.type } });
    if (!put.ok) throw new Error("The image did not upload. Try again.");
    const checked = await fetch(`/api/studio/uploads/${created.id}/complete`, { method: "POST" });
    const result = await checked.json();
    if (!checked.ok) throw new Error(result.error?.message ?? "That image cannot be used.");
    return { uploadId: result.id, width: result.width, height: result.height, previewUrl: URL.createObjectURL(file) };
  }, []);

  return { clips, loaded, make, remove, upload, submitting, blocker, dismissBlocker: () => setBlocker(null) };
}
