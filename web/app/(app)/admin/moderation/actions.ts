"use server";

/**
 * The admin view's actions (docs/video-launch-prompt.md, 10.5). Each checks
 * the caller is an admin itself: a server action is a public endpoint, and the
 * page hiding its form is not a permission.
 */

import { revalidatePath } from "next/cache";
import { notFound } from "next/navigation";

import { isAdmin } from "@/lib/admin";
import { auth } from "@/lib/auth";
import type { Report } from "@/lib/db/schema";
import { createReport, resolveReport } from "@/lib/repo/reports";

const REASONS: Report["reason"][] = ["likeness", "minor", "sexual", "violence", "other"];

async function assertAdmin(): Promise<void> {
  const session = await auth();
  if (!isAdmin(session?.user?.email)) notFound();
}

export async function recordReportAction(form: FormData): Promise<void> {
  await assertAdmin();
  const reason = String(form.get("reason")) as Report["reason"];
  if (!REASONS.includes(reason)) throw new Error("Unknown reason.");
  const generationId = String(form.get("generationId") ?? "").trim() || null;
  const report = await createReport({
    generationId,
    reason,
    details: String(form.get("details") ?? "").slice(0, 4000),
    reporterEmail: String(form.get("reporterEmail") ?? "").trim() || null,
  });
  // Likeness and minors: the content comes down while it is looked at (10.5).
  if (generationId && (reason === "likeness" || reason === "minor")) {
    await resolveReport(report.id, "takedown", `Taken down on report (${reason}), pending review.`);
  }
  revalidatePath("/admin/moderation");
}

export async function resolveReportAction(form: FormData): Promise<void> {
  await assertAdmin();
  const action = String(form.get("action"));
  if (action !== "takedown" && action !== "dismiss") throw new Error("Unknown action.");
  await resolveReport(String(form.get("id")), action, String(form.get("resolution") ?? "").slice(0, 2000) || action);
  revalidatePath("/admin/moderation");
}
