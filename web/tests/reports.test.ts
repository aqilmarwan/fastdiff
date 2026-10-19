/**
 * Reports and takedowns (docs/video-launch-prompt.md, 10.5): only an admin can
 * act, a takedown removes the content at once and keeps the record, and a
 * report of a likeness or a minor takes the content down as it is recorded.
 */

import { eq } from "drizzle-orm";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { recordReportAction, resolveReportAction } from "@/app/(app)/admin/moderation/actions";
import { isAdmin } from "@/lib/admin";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { generations, reports } from "@/lib/db/schema";
import { createGeneration, markSucceeded } from "@/lib/repo/generations";
import { createReport, resolveReport } from "@/lib/repo/reports";
import { clipKey, posterKey } from "@/lib/storage";

import { makeUser } from "./helpers";
import { testStore } from "./memory-storage";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
vi.mock("next/cache", () => ({ revalidatePath: vi.fn() }));
const signedInAs = (email: string | null) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValue(email ? { user: { id: "x", email } } : null);

const METRICS = { cold: false, latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 }, throughputStepsPerSec: 1, vramPeakGB: 1 };
const INPUT = { variantId: "int8-base", prompt: "p", negativePrompt: "", steps: 30, guidance: 6.5, seed: 1, width: 1024, height: 1024 };

beforeAll(() => {
  vi.stubEnv("ADMIN_EMAILS", "founder@example.test, ops@example.test");
});
afterEach(() => signedInAs(null));

async function clip(name: string) {
  const user = await makeUser(name);
  const job = await createGeneration(user.actor, INPUT);
  await db.update(generations).set({ kind: "video", status: "succeeded", mediaKey: clipKey(user.id, job.id), posterKey: posterKey(user.id, job.id) }).where(eq(generations.id, job.id));
  await testStore.put(clipKey(user.id, job.id), new Uint8Array([1]), "video/mp4");
  await testStore.put(posterKey(user.id, job.id), new Uint8Array([1]), "image/webp");
  return { user, id: job.id };
}

describe("admins", () => {
  it("are exactly the emails listed, in any case", () => {
    expect(isAdmin("Founder@Example.test")).toBe(true);
    expect(isAdmin("someone@example.test")).toBe(false);
    expect(isAdmin(null)).toBe(false);
  });
});

describe("a takedown", () => {
  it("removes a clip's files at once and keeps the record", async () => {
    const { user, id } = await clip("takedown-clip");
    const report = await createReport({ generationId: id, reason: "violence", details: "", reporterEmail: null });
    await resolveReport(report.id, "takedown", "Graphic violence.");
    expect(testStore.objects.has(clipKey(user.id, id))).toBe(false);
    expect(testStore.objects.has(posterKey(user.id, id))).toBe(false);
    const [row] = await db.select().from(generations).where(eq(generations.id, id));
    expect(row).toMatchObject({ status: "canceled", mediaKey: null, error: "Taken down: Graphic violence." });
    const [resolved] = await db.select().from(reports).where(eq(reports.id, report.id));
    expect(resolved.status).toBe("actioned");
  });

  it("removes an image kept in the database", async () => {
    const user = await makeUser("takedown-image");
    const job = await createGeneration(user.actor, INPUT);
    await markSucceeded(job.id, { imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS });
    const report = await createReport({ generationId: job.id, reason: "other", details: "", reporterEmail: null });
    await resolveReport(report.id, "takedown", "Breaks the rules.");
    const [row] = await db.select().from(generations).where(eq(generations.id, job.id));
    expect(row.imageUrl).toBeNull();
  });

  it("is not taken when a report is dismissed", async () => {
    const { user, id } = await clip("takedown-dismissed");
    const report = await createReport({ generationId: id, reason: "other", details: "", reporterEmail: null });
    await resolveReport(report.id, "dismiss", "Nothing wrong.");
    expect(testStore.objects.has(clipKey(user.id, id))).toBe(true);
  });
});

describe("the admin actions", () => {
  const form = (fields: Record<string, string>) => {
    const data = new FormData();
    for (const [name, value] of Object.entries(fields)) data.set(name, value);
    return data;
  };

  it("take a reported likeness down as it is recorded", async () => {
    signedInAs("founder@example.test");
    const { user, id } = await clip("action-likeness");
    await recordReportAction(form({ generationId: id, reason: "likeness", details: "This is me, without my consent.", reporterEmail: "me@example.test" }));
    expect(testStore.objects.has(clipKey(user.id, id))).toBe(false);
  });

  it("do nothing for anyone who is not an admin", async () => {
    signedInAs("someone@example.test");
    const { user, id } = await clip("action-outsider");
    await expect(recordReportAction(form({ generationId: id, reason: "likeness" }))).rejects.toThrow();
    const report = await createReport({ generationId: id, reason: "other", details: "", reporterEmail: null });
    await expect(resolveReportAction(form({ id: report.id, action: "takedown" }))).rejects.toThrow();
    expect(testStore.objects.has(clipKey(user.id, id))).toBe(true);
  });
});
