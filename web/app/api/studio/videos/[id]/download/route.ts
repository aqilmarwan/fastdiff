/**
 * GET /api/studio/videos/:id/download -- the clip as a download: a redirect to
 * a short-lived signed URL that saves under a name saying what it is. The MP4
 * comes straight from storage, never through this function.
 */

import { resolveActor } from "@/lib/api/handler";
import { getVideo } from "@/lib/repo/videos";
import { videoDownload } from "@/lib/video/urls";

export async function GET(request: Request, { params }: { params: Promise<{ id: string }> }): Promise<Response> {
  const { actor } = await resolveActor(request, { keys: false, anonymous: "off" });
  const row = actor ? await getVideo(actor, (await params).id) : null;
  const signed = row ? await videoDownload(row) : null;
  if (!signed) return new Response("Not found", { status: 404 });
  return Response.redirect(signed.url, 302);
}
