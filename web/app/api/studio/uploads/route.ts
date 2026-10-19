/**
 * POST /api/studio/uploads -- start an upload of a start image to animate
 * (docs/video-launch-prompt.md, 10.2). Answers with a presigned PUT for the
 * image; then POST /api/studio/uploads/{id}/complete to have it checked. Only a
 * completed, approved upload can start a clip.
 */

import { ApiError } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { beginUploadBody } from "@/lib/api/schemas";
import { parseBody } from "@/lib/api/validate";
import { videoAllowed } from "@/lib/video/service";
import { beginUpload, serializeUpload } from "@/lib/video/uploads";

export const POST = authenticated(
  "/api/studio/uploads",
  async ({ request, actor }) => {
    if (!(await videoAllowed(actor))) throw new ApiError("forbidden", "Video is not available on your account yet.");
    const { contentType } = await parseBody(request, beginUploadBody);
    const { upload, put } = await beginUpload(actor, contentType);
    return ok(serializeUpload(upload, put), 201);
  }, { keys: false, anonymous: "off" },
);
