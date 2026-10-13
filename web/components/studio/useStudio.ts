"use client";

import { useCallback, useEffect, useRef, useState } from "react";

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
  seed: number;
  steps: number;
  guidance: number;
  imageUrl: string | null;
  error: string | null;
  metrics: { latencyMs: { total: number; denoise: number; vaeDecode: number }; throughputStepsPerSec: number; vramPeakGB: number } | null;
  createdAt: string;
};

export type Batch = {
  key: string;
  prompt: string;
  mode: ModeId;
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
  negativePrompt?: string;
  guidance?: number;
  seed?: number;
};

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

  const generate = useCallback(
    async (request: GenerateRequest) => {
      setSubmitting(true);
      setBlocker(null);
      try {
        const response = await fetch("/api/studio/generations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request),
        });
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
    [poll, setWallet],
  );

  return { batches, generate, submitting, blocker, dismissBlocker: () => setBlocker(null) };
}
