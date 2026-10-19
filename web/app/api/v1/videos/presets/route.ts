/**
 * GET /v1/videos/presets -- the camera moves a clip can start with
 * (docs/video-launch-prompt.md, section 8): pass an `id` as `preset`.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { preflight } from "@/lib/api/cors";
import { CAMERA_PRESETS } from "@/lib/video/presets";

export const OPTIONS = preflight;

export const GET = authenticated("/v1/videos/presets", async () => ok({ data: CAMERA_PRESETS }));
