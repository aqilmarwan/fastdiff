"use server";

import { revalidatePath } from "next/cache";

import { requireActor } from "@/lib/console/session";
import { setClipEmails } from "@/lib/repo/settings";

/** Turn the "your clip is ready" email on or off (lib/video/notify.ts). */
export async function setClipEmailsAction(formData: FormData): Promise<void> {
  const actor = await requireActor("/settings");
  await setClipEmails(actor, formData.get("on") === "true");
  revalidatePath("/settings");
}
