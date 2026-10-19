/**
 * POST /api/internal/video-jobs/:id -- a GPU app's signed callback saying how
 * a clip ended (docs/video-launch-prompt.md, 9.1). Not for browsers or API
 * keys: the HMAC signature is the only credential (lib/video/signature.ts).
 */

import { handleVideoCallback } from "@/lib/video/callback";
import { SIGNATURE_HEADER } from "@/lib/video/signature";

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }): Promise<Response> {
  const { id } = await params;
  const result = await handleVideoCallback(id, await request.text(), request.headers.get(SIGNATURE_HEADER));
  return Response.json(result.body, { status: result.status });
}
