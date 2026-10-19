/**
 * The contract between the web app and a video GPU app (docs/video-launch-
 * prompt.md, sections 9.1 and 13). The engine track builds its serving apps
 * to this; the demo backend (demo-backend.ts) fakes it in-process.
 *
 * Submit returns at once with a call id: the render runs on the GPU's own
 * time. The app writes the MP4 and its poster straight to the presigned URLs
 * it is given -- the clip never passes through this app -- then POSTs a signed
 * callback (signature.ts) saying how it ended. Status lets the reconciler ask
 * after a call whose callback never came.
 */

import type { VideoMetrics } from "@/lib/db/schema";
import type { VideoTask } from "@/lib/pricing/video";

export type VideoSubmission = {
  jobId: string;
  variantId: string;
  task: VideoTask;
  prompt: string;
  seed: number;
  width: number;
  height: number;
  frames: number;
  fps: number;
  steps: number;
  /** A signed URL of the exact start frame (already cropped and sized), for image-to-video. */
  startImageUrl: string | null;
  /** Presigned PUTs: `clip` takes video/mp4, `poster` image/webp. */
  outputs: { clip: string; poster: string };
  callbackUrl: string;
};

/** What the GPU app POSTs to the callback URL, signed. */
export type VideoCallback = {
  jobId: string;
  callId: string;
  outcome: "succeeded" | "failed" | "withheld";
  metrics?: VideoMetrics;
  error?: string;
  /** The output check on sampled frames (10.3): what decided it, and the scores. */
  moderation?: { classifier: string; version: string; scores: Record<string, number>; reason?: string };
};

export type VideoCallStatus = { state: "running" } | { state: "finished" } | { state: "failed"; error: string } | { state: "unknown" };

export interface VideoBackend {
  readonly kind: "demo" | "remote";
  submit(submission: VideoSubmission): Promise<{ callId: string }>;
  status(callId: string): Promise<VideoCallStatus>;
}

/**
 * A served GPU app, over HTTP. One app per mode, listed in VIDEO_BACKENDS as
 * `mode=url` pairs (e.g. `cinema=https://...,quick=https://...`), with
 * VIDEO_BACKEND_TOKEN as the bearer both ways in.
 */
export class RemoteVideoBackend implements VideoBackend {
  readonly kind = "remote" as const;

  constructor(
    private readonly url: string,
    private readonly token: string | undefined,
  ) {}

  private headers() {
    return { "Content-Type": "application/json", ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}) };
  }

  async submit(submission: VideoSubmission) {
    const response = await fetch(`${this.url}/submit`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify(submission),
      signal: AbortSignal.timeout(30_000),
    });
    if (!response.ok) throw new Error(`The video service refused the job: ${response.status} ${await response.text()}`);
    const { callId } = (await response.json()) as { callId?: string };
    if (!callId) throw new Error("The video service accepted the job but returned no call id.");
    return { callId };
  }

  async status(callId: string): Promise<VideoCallStatus> {
    const response = await fetch(`${this.url}/calls/${encodeURIComponent(callId)}`, { headers: this.headers(), signal: AbortSignal.timeout(15_000) });
    if (response.status === 404) return { state: "unknown" };
    if (!response.ok) throw new Error(`The video service could not report on ${callId}: ${response.status}`);
    return (await response.json()) as VideoCallStatus;
  }
}
