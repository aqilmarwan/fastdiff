/**
 * POST /api/studio/uploads/{id}/complete -- check an uploaded start image and make it
 * usable (lib/video/uploads.ts). A refused image is deleted at once and the
 * answer is content_blocked with the reason.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { completeUpload, serializeUpload } from "@/lib/video/uploads";

type Params = { params: Promise<{ id: string }> };

export const POST = authenticated<Params>(
  "/api/studio/uploads/{id}/complete",
  async ({ actor }, { params }) => {
    const { upload } = await completeUpload(actor, (await params).id);
    return ok(serializeUpload(upload));
  }, { keys: false, anonymous: "off" },
);
