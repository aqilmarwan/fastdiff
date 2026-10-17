"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import type { AspectId } from "@/lib/aspects";
import type { ModeId } from "@/lib/pricing/config";

import { useWallet } from "./WalletContext";

/** A job as the studio routes return it (lib/api/serialize.ts). */
export type Job = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  prompt: string;
  negativePrompt: string;
  mode: ModeId | null;
  priceMicros: number;
  /** The image this one is an Upscale 2x of; null for an image made from a prompt. */
  sourceId: string | null;
  seed: number;
  steps: number;
  guidance: number;
  width: number;
  height: number;
  imageUrl: string | null;
  error: string | null;
  metrics: { latencyMs: { total: number; denoise: number; vaeDecode: number }; throughputStepsPerSec: number; vramPeakGB: number } | null;
  createdAt: string;
  /**
   * Client-side only: the latest live preview while the image forms -- a real
   * frame from the engine (inference/previews.py), streamed by the generate
   * route -- and the step it was taken at.
   */
  preview?: { image: string; step: number; totalSteps: number; finishing?: boolean };
};

export type Batch = {
  key: string;
  prompt: string;
  /** The mode it was made in; null for an Upscale 2x, which runs no mode. */
  mode: ModeId | null;
  jobs: Job[];
  /** Client clock when the request went out, for the elapsed-time readout. */
  startedAt: number;
};

/** Why the last generate did not happen, in terms the UI can act on. */
export type Blocker =
  | { kind: "signup"; message: string }
  | { kind: "topup"; message: string }
  | { kind: "error"; message: string };

export type GenerateRequest = {
  prompt: string;
  mode: ModeId;
  n: number;
  aspect?: AspectId;
  negativePrompt?: string;
  guidance?: number;
  seed?: number;
};

/** What the generate route streams after the created batch (app/api/studio/generations/route.ts). */
type StreamEvent =
  | { type: "preview"; id: string; step: number; totalSteps: number; image: string }
  | { type: "progress"; id: string; step: number; totalSteps: number }
  | { type: "status"; id: string; stage: string }
  | { type: "job"; job: Job }
  | { type: "end" };

const POLL_MS = 1000;
const SETTLED = new Set(["succeeded", "failed", "canceled"]);

export const isSettled = (job: Job) => SETTLED.has(job.status);

export function useStudio() {
  const { setWallet } = useWallet();
  const [batches, setBatches] = useState<Batch[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [blocker, setBlocker] = useState<Blocker | null>(null);
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>());

  // Stop polling if the studio goes away mid-batch.
  useEffect(() => {
    const live = timers.current;
    return () => live.forEach(clearTimeout);
  }, []);

  /**
   * Poll a batch's open jobs until each settles.
   *
   * What is still open is decided from the fetched jobs themselves, never read
   * back out of a state updater: React may run an updater after this code has
   * moved on, which would stop polling with tiles still spinning. A job that
   * could not be fetched stays open. Ten minutes is a ceiling, not a timeout
   * the backend knows about: the reconciler fails (and refunds) anything that
   * old long before then.
   */
  const poll = useCallback((key: string, ids: string[]) => {
    const deadline = Date.now() + 10 * 60_000;
    const run = (pending: string[]) => {
      const timer = setTimeout(async () => {
        timers.current.delete(timer);
        const fresh = await Promise.all(
          pending.map(async (id) => {
            try {
              const response = await fetch(`/api/studio/generations/${id}`, { cache: "no-store" });
              return response.ok ? ((await response.json()) as Job) : null;
            } catch {
              return null;
            }
          }),
        );
        const byId = new Map(fresh.filter((job): job is Job => job !== null).map((job) => [job.id, job]));
        setBatches((current) =>
          current.map((batch) =>
            batch.key === key ? { ...batch, jobs: batch.jobs.map((job) => byId.get(job.id) ?? job) } : batch,
          ),
        );
        const open = pending.filter((id) => {
          const job = byId.get(id);
          return !job || !isSettled(job);
        });
        if (open.length > 0 && Date.now() < deadline) run(open);
      }, POLL_MS);
      timers.current.add(timer);
    };
    run(ids);
  }, []);

  /** Apply a change to one job of one batch. */
  const updateJob = useCallback((key: string, id: string, change: (job: Job) => Job) => {
    setBatches((current) =>
      current.map((batch) =>
        batch.key === key ? { ...batch, jobs: batch.jobs.map((job) => (job.id === id ? change(job) : job)) } : batch,
      ),
    );
  }, []);

  /**
   * Follow a batch live: previews as the GPU makes them, then each recorded
   * job. If the stream breaks before every job has settled, whatever is still
   * open falls back to polling -- the work never depended on the stream.
   */
  const follow = useCallback(
    async (key: string, jobs: Job[], reader: ReadableStreamDefaultReader<Uint8Array>, decoder: TextDecoder, buffered: string) => {
      const open = new Set(jobs.map((job) => job.id));
      let buffer = buffered;
      const handle = (event: StreamEvent) => {
        if (event.type === "preview") {
          updateJob(key, event.id, (job) =>
            isSettled(job) ? job : { ...job, status: "running", preview: { image: event.image, step: event.step, totalSteps: event.totalSteps } },
          );
        } else if (event.type === "status" && event.stage === "decode") {
          // Denoising is done and the full-size image is being decoded and saved.
          updateJob(key, event.id, (job) => (job.preview ? { ...job, preview: { ...job.preview, finishing: true } } : job));
        } else if (event.type === "job") {
          open.delete(event.job.id);
          updateJob(key, event.job.id, (job) => ({ ...event.job, preview: job.preview }));
        }
      };
      try {
        for (;;) {
          for (const event of drain()) handle(event);
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
        }
      } catch {
        // The connection dropped; polling picks up below.
      }
      if (open.size > 0) poll(key, [...open]);

      function* drain(): Generator<StreamEvent> {
        let boundary: number;
        while ((boundary = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          if (frame.startsWith("data: ")) yield JSON.parse(frame.slice(6)) as StreamEvent;
        }
      }
    },
    [poll, updateJob],
  );

  const generate = useCallback(
    async (request: GenerateRequest) => {
      setSubmitting(true);
      setBlocker(null);
      try {
        const response = await fetch("/api/studio/generations", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify(request),
        });

        if (response.status === 202 && response.headers.get("content-type")?.includes("text/event-stream") && response.body) {
          // The first event is the created batch, exactly what the JSON reply carries.
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          let created: { data: Job[]; wallet: Parameters<typeof setWallet>[0] } | null = null;
          while (!created) {
            const { value, done } = await reader.read();
            if (done) throw new Error("stream closed before the batch was created");
            buffer += decoder.decode(value, { stream: true });
            const boundary = buffer.indexOf("\n\n");
            if (boundary === -1) continue;
            created = JSON.parse(buffer.slice(6, boundary));
            buffer = buffer.slice(boundary + 2);
          }
          const key = crypto.randomUUID();
          const jobs = created.data;
          setBatches((current) => [{ key, prompt: request.prompt, mode: request.mode, jobs, startedAt: Date.now() }, ...current]);
          setWallet(created.wallet);
          void follow(key, jobs, reader, decoder, buffer);
          return;
        }

        const body = await response.json();
        if (response.status === 202) {
          const key = crypto.randomUUID();
          const jobs = body.data as Job[];
          setBatches((current) => [{ key, prompt: request.prompt, mode: request.mode, jobs, startedAt: Date.now() }, ...current]);
          setWallet(body.wallet);
          poll(key, jobs.map((job) => job.id));
          return;
        }

        const message: string = body.error?.message ?? "That did not work. Try again in a moment.";
        if (body.error?.code === "free_limit_reached") setBlocker({ kind: "signup", message });
        else if (body.error?.code === "insufficient_credit") setBlocker({ kind: "topup", message });
        else setBlocker({ kind: "error", message });
      } catch {
        setBlocker({ kind: "error", message: "Could not reach the studio. Check your connection and try again." });
      } finally {
        setSubmitting(false);
      }
    },
    [follow, poll, setWallet],
  );

  /** Upscale 2x one finished image: paid from credit, followed like a batch of one. */
  const upscale = useCallback(
    async (job: Job) => {
      setBlocker(null);
      try {
        const response = await fetch(`/api/studio/generations/${job.id}/upscale`, { method: "POST" });
        const body = await response.json();
        if (response.status === 202) {
          const key = crypto.randomUUID();
          const jobs = body.data as Job[];
          setBatches((current) => [{ key, prompt: job.prompt, mode: null, jobs, startedAt: Date.now() }, ...current]);
          setWallet(body.wallet);
          poll(key, jobs.map((created) => created.id));
          return;
        }
        const message: string = body.error?.message ?? "That did not work. Try again in a moment.";
        setBlocker(body.error?.code === "insufficient_credit" ? { kind: "topup", message } : { kind: "error", message });
      } catch {
        setBlocker({ kind: "error", message: "Could not reach the studio. Check your connection and try again." });
      }
    },
    [poll, setWallet],
  );

  return { batches, generate, upscale, submitting, blocker, dismissBlocker: () => setBlocker(null) };
}
