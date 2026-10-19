/**
 * A video backend with no GPU, for development and tests (docs/video-launch-
 * prompt.md, 9.5). It keeps the real contract (backend.ts) end to end: the
 * clip and its poster are PUT to the presigned URLs, and the outcome comes
 * back as a signed callback through the real handler. Only the render is fake.
 *
 * The clip is a real one: the site's own media for the format (lib/media), so
 * the studio plays something true to life; with no media origin configured it
 * falls back to a few placeholder bytes, which tests use.
 *
 * Markers in the prompt choose an outcome, so every state can be seen:
 *   [demo:fail]  the render fails        [demo:withhold]  the output check blocks it
 *   [demo:lost]  no callback ever comes  [demo:slow]      takes 20 s instead of a few
 */

import { mediaUrl, recordedMedia } from "@/lib/media";
import type { VideoFormatId } from "@/lib/pricing/video";

import type { VideoBackend, VideoCallStatus, VideoCallback, VideoSubmission } from "./backend";

/** What happens to a callback: posted to the app in production, delivered in-process here. */
export type CallbackDelivery = (url: string, body: string) => Promise<void>;

const PLACEHOLDER_MP4 = new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112, 105, 115, 111, 109, 0, 0, 2, 0, 105, 115, 111, 109, 105, 115, 111, 50]);
const PLACEHOLDER_WEBP = new Uint8Array([82, 73, 70, 70, 26, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 13, 0, 0, 0, 47, 0, 0, 0, 16, 7, 16, 17, 17, 136, 136, 254, 7, 0]);

/** A real clip and poster of the site's own, nearest the format, when the media origin is reachable. */
async function sampleMedia(format: VideoFormatId): Promise<{ clip: Uint8Array; poster: Uint8Array }> {
  const tall = format === "9:16";
  const item = recordedMedia().find((each) => each.videos?.some((video) => video.codec === "h264") && (tall ? each.height > each.width : each.width > each.height));
  const video = item?.videos?.filter((each) => each.codec === "h264").sort((a, b) => a.width - b.width)[0];
  const poster = item?.posters.find((each) => each.format === "webp");
  if (!video || !poster || !process.env.NEXT_PUBLIC_MEDIA_ORIGIN) return { clip: PLACEHOLDER_MP4, poster: PLACEHOLDER_WEBP };
  try {
    const [clip, still] = await Promise.all([fetch(mediaUrl(video.path)), fetch(mediaUrl(poster.path))]);
    if (!clip.ok || !still.ok) throw new Error("sample media unavailable");
    return { clip: new Uint8Array(await clip.arrayBuffer()), poster: new Uint8Array(await still.arrayBuffer()) };
  } catch {
    return { clip: PLACEHOLDER_MP4, poster: PLACEHOLDER_WEBP };
  }
}

export class DemoVideoBackend implements VideoBackend {
  readonly kind = "demo" as const;
  private calls = new Map<string, VideoCallStatus>();
  /** Renders in progress, so tests can wait for them. */
  readonly pending = new Set<Promise<void>>();

  constructor(
    private readonly deliver: CallbackDelivery,
    private readonly delayMs = Number(process.env.VIDEO_DEMO_DELAY_MS ?? 4000),
  ) {}

  async submit(submission: VideoSubmission) {
    const callId = `demo-${crypto.randomUUID()}`;
    this.calls.set(callId, { state: "running" });
    const work = this.render(callId, submission).finally(() => this.pending.delete(work));
    this.pending.add(work);
    return { callId };
  }

  async status(callId: string): Promise<VideoCallStatus> {
    return this.calls.get(callId) ?? { state: "unknown" };
  }

  private async render(callId: string, job: VideoSubmission): Promise<void> {
    const marker = /\[demo:(fail|withhold|lost|slow)\]/.exec(job.prompt)?.[1];
    const started = Date.now();
    await new Promise((resolve) => setTimeout(resolve, marker === "slow" ? 20_000 : this.delayMs));
    if (marker === "lost") return;

    const callback: VideoCallback = { jobId: job.jobId, callId, outcome: "succeeded" };
    if (marker === "fail") {
      callback.outcome = "failed";
      callback.error = "The demo render was told to fail.";
    } else {
      const format: VideoFormatId = job.height > job.width ? "9:16" : "16:9";
      const media = await sampleMedia(format);
      const put = (url: string, body: Uint8Array, type: string) =>
        fetch(url, { method: "PUT", body: body as BodyInit, headers: { "Content-Type": type } }).then((response) => {
          if (!response.ok) throw new Error(`upload refused: ${response.status}`);
        });
      await Promise.all([put(job.outputs.clip, media.clip, "video/mp4"), put(job.outputs.poster, media.poster, "image/webp")]);
      const seconds = (Date.now() - started) / 1000;
      callback.metrics = { cold: false, coldStartSeconds: 0, gpuSeconds: seconds, renderSeconds: seconds };
      callback.moderation = { classifier: "demo", version: "0", scores: { nsfw: marker === "withhold" ? 0.99 : 0.01 } };
      if (marker === "withhold") {
        callback.outcome = "withheld";
        callback.moderation.reason = "The demo output check was told to block it.";
      }
    }
    this.calls.set(callId, callback.outcome === "failed" ? { state: "failed", error: callback.error! } : { state: "finished" });
    await this.deliver(job.callbackUrl, JSON.stringify(callback));
  }
}
