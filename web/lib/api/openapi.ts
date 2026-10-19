/**
 * OpenAPI 3.1 document.
 *
 * Every schema in `components` is generated from the Zod schemas in
 * lib/api/schemas.ts -- the same objects the server validates with -- so the
 * published contract cannot drift from what the API actually accepts. Change a
 * bound in schemas.ts and the docs change with it.
 *
 * Operation prose (summaries, descriptions, which errors an endpoint can raise)
 * is authored here. That part is documentation, not contract, and there is
 * nothing to derive it from.
 *
 * Generated with `io: "input"`, which reports fields carrying a `.default()` as
 * optional. That is what a client needs to know: it may omit them. No response
 * schema has defaults, so they are unaffected.
 */

import { z } from "zod";

import "./schemas";
import { limits } from "./ratelimit";
import { BRAND } from "@/lib/brand";
import { videoRollout } from "@/lib/video/service";

type Json = Record<string, unknown>;

const ref = (id: string) => ({ $ref: `#/components/schemas/${id}` });

function components(): Json {
  const { schemas } = z.toJSONSchema(z.globalRegistry, {
    target: "draft-2020-12",
    io: "input",
    uri: (id) => `#/components/schemas/${id}`,
  }) as { schemas: Record<string, Json> };

  // `$schema` and `$id` are meaningful in standalone JSON Schema documents and
  // noise inside an OpenAPI components block.
  return Object.fromEntries(
    Object.entries(schemas).map(([id, schema]) => {
      const rest = { ...schema };
      delete rest.$schema;
      delete rest.$id;
      return [id, rest];
    }),
  );
}

const errorResponse = (description: string) => ({
  description,
  content: { "application/json": { schema: ref("Error") } },
});

/** Errors every authenticated endpoint can return. */
const commonErrors = {
  "401": errorResponse("Missing, malformed, or revoked credentials."),
  "429": errorResponse("Rate limit or monthly safety cap exceeded."),
  "500": errorResponse("Unexpected server error. The requestId identifies the request."),
};

const jsonBody = (id: string) => ({
  required: true,
  content: { "application/json": { schema: ref(id) } },
});

const jsonResponse = (description: string, id: string) => ({
  description,
  content: { "application/json": { schema: ref(id) } },
});

function queryParams(properties: Record<string, Json>) {
  return Object.entries(properties).map(([name, schema]) => ({
    name,
    in: "query",
    required: false,
    schema,
    description: (schema as { description?: string }).description,
  }));
}

export function openApiDocument(origin: string): Json {
  const schemas = components();
  const propertiesOf = (id: string): Record<string, Json> =>
    ((schemas[id] as { properties?: Record<string, Json> } | undefined)?.properties ?? {});

  const listQuery = propertiesOf("ListGenerationsQuery");
  const usageParams = propertiesOf("UsageQuery");

  return {
    openapi: "3.1.0",
    info: {
      title: `${BRAND.name} API`,
      version: "1.0.0",
      summary: "Quantised SDXL image generation with honest, server-measured metrics.",
      description: [
        "Generate images from prompts using SDXL served as prebuilt TensorRT",
        "engines, and get back the measurements that matter: cold-load, denoise",
        "and VAE latency, throughput, and peak VRAM, taken server-side around the",
        "real work.",
        "",
        "Generation is asynchronous. `POST /v1/generations` returns `202` with a",
        "`queued` job; poll `GET /v1/generations/{id}` until `status` is",
        "`succeeded` or `failed`. Generations are serialized on a single warm GPU,",
        "so a job may sit queued while another finishes.",
        "",
        `Rate limit: ${limits.perMinute()} requests per minute per key.`,
        `Monthly quota: ${limits.monthlyQuota()} generations per account.`,
      ].join("\n"),
      license: { name: "MIT" },
    },
    servers: [{ url: origin, description: "This deployment" }],
    security: [{ apiKey: [] }],
    tags: [
      { name: "Generations", description: "Create and inspect image generation jobs." },
      { name: "Variants", description: "The precision x style engines available." },
      { name: "API keys", description: "Mint and revoke credentials." },
      { name: "Usage", description: "Request volume and quota headroom." },
      ...(videoRollout() === "off" ? [] : [{ name: "Videos", description: "Five-second silent clips, from a prompt or a start image." }]),
      { name: "System", description: "Liveness." },
    ],
    paths: {
      "/v1/generations": {
        post: {
          tags: ["Generations"],
          operationId: "createGeneration",
          summary: "Queue a generation",
          description: [
            "Accepts the job and returns immediately with `status: \"queued\"`.",
            "Poll the returned id, or the `Location` header, until it settles.",
            "",
            "The price is debited from your credit balance when the job is queued,",
            "and `priceMicros` on the job says how much (in millionths of a dollar).",
            "A job that fails or is canceled is refunded in full, automatically.",
            "",
            "Priced by engine and step count: the cheapest mode on that engine that",
            "covers your steps, scaling with steps beyond the largest. An engine with",
            "no price yet is refused with 400.",
          ].join("\n"),
          requestBody: jsonBody("CreateGenerationRequest"),
          responses: {
            "202": jsonResponse("Job accepted, queued and paid for.", "Generation"),
            "400": errorResponse("Body failed validation, or the engine is not on sale. `details` lists the fields."),
            "402": errorResponse(
              "Not enough credit. `details` carries `requiredMicros` and `balanceMicros`. Nothing was charged.",
            ),
            ...commonErrors,
          },
        },
        get: {
          tags: ["Generations"],
          operationId: "listGenerations",
          summary: "List generations",
          description:
            "Your generations, newest first. Filter by `status` or `variantId`, page with `limit` and `offset`.",
          parameters: queryParams(listQuery),
          responses: {
            "200": jsonResponse("A page of generations.", "GenerationList"),
            "400": errorResponse("Invalid query parameters."),
            ...commonErrors,
          },
        },
      },
      "/v1/generations/{id}": {
        parameters: [
          { name: "id", in: "path", required: true, schema: { type: "string" } },
        ],
        get: {
          tags: ["Generations"],
          operationId: "getGeneration",
          summary: "Fetch a generation",
          description:
            "Poll this until `status` is `succeeded` or `failed`. On success, `imageUrl` holds a base64 data URL and `metrics` the server-measured timings.",
          responses: {
            "200": jsonResponse("The generation.", "Generation"),
            "404": errorResponse("No such generation, or it belongs to another account."),
            ...commonErrors,
          },
        },
        delete: {
          tags: ["Generations"],
          operationId: "cancelGeneration",
          summary: "Cancel a generation",
          description: "Only while `queued` or `running`. Finished jobs return 409.",
          responses: {
            "200": jsonResponse("The canceled generation.", "Generation"),
            "404": errorResponse("No such generation, or it belongs to another account."),
            "409": errorResponse("Already finished, so it cannot be canceled."),
            ...commonErrors,
          },
        },
      },
      "/v1/variants": {
        get: {
          tags: ["Variants"],
          operationId: "listVariants",
          summary: "List variants",
          description:
            "The engines you can pass as `variantId`, with their registered size, VRAM, throughput and quality.",
          responses: {
            "200": {
              description: "Available variants.",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: { data: { type: "array", items: ref("Variant") } },
                    required: ["data"],
                  },
                },
              },
            },
            "502": errorResponse("The inference backend is unreachable."),
            ...commonErrors,
          },
        },
      },
      "/v1/keys": {
        get: {
          tags: ["API keys"],
          operationId: "listApiKeys",
          summary: "List API keys",
          description: "Metadata only. Secrets are not recoverable after creation.",
          responses: {
            "200": {
              description: "Your keys.",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: { data: { type: "array", items: ref("ApiKey") } },
                    required: ["data"],
                  },
                },
              },
            },
            ...commonErrors,
          },
        },
        post: {
          tags: ["API keys"],
          operationId: "createApiKey",
          summary: "Create an API key",
          description: [
            "Requires a signed-in console session; a key cannot mint another key.",
            "",
            "The `key` field in the response is the only time the secret is shown.",
            "Store it before closing the response.",
          ].join("\n"),
          requestBody: jsonBody("CreateApiKeyRequest"),
          responses: {
            "201": jsonResponse("Key created. `key` appears only here.", "CreatedApiKey"),
            "400": errorResponse("Body failed validation."),
            "403": errorResponse("Requires a console session, not an API key."),
            ...commonErrors,
          },
        },
      },
      "/v1/keys/{id}": {
        parameters: [
          { name: "id", in: "path", required: true, schema: { type: "string" } },
        ],
        delete: {
          tags: ["API keys"],
          operationId: "revokeApiKey",
          summary: "Revoke an API key",
          description: "Takes effect immediately. History the key produced is kept.",
          responses: {
            "200": jsonResponse("The revoked key.", "ApiKey"),
            "403": errorResponse("Requires a console session, not an API key."),
            "404": errorResponse("No such key, or it belongs to another account."),
            "409": errorResponse("Already revoked."),
            ...commonErrors,
          },
        },
      },
      "/v1/usage": {
        get: {
          tags: ["Usage"],
          operationId: "getUsage",
          summary: "Usage and quota",
          description:
            "Request counts and error rate over a window, plus generations used against this month's quota.",
          parameters: queryParams(usageParams),
          responses: {
            "200": jsonResponse("Usage summary.", "Usage"),
            "400": errorResponse("Invalid query parameters."),
            ...commonErrors,
          },
        },
      },
      ...(videoRollout() === "off" ? {} : videoPaths(propertiesOf("ListVideosQuery"))),
      "/health": {
        get: {
          tags: ["System"],
          operationId: "health",
          summary: "Liveness",
          description:
            "Unauthenticated. Stays 200 when only the inference backend is down, since reads and queueing still work. 503 means the database is unreachable.",
          security: [],
          responses: {
            "200": { description: "Healthy." },
            "503": { description: "Database unreachable." },
          },
        },
      },
    },
    components: {
      schemas,
      securitySchemes: {
        apiKey: {
          type: "http",
          scheme: "bearer",
          description:
            "Send your key as `Authorization: Bearer fd_live_...`. Create one in the console; it is shown only at creation.",
        },
      },
    },
  };
}

/**
 * The video endpoints (docs/video-launch-prompt.md, section 11), published
 * only while video is rolled out: the document never advertises what a key
 * cannot use.
 */
function videoPaths(listQuery: Record<string, Json>): Json {
  const idParam = [{ name: "id", in: "path", required: true, schema: { type: "string" } }];
  return {
    "/v1/videos": {
      post: {
        tags: ["Videos"],
        operationId: "createVideo",
        summary: "Make a clip",
        description: [
          "Queues a five-second silent clip and debits its price at once. Answers `202` with a `queued` job;",
          "poll `GET /v1/videos/{id}` until `status` is `succeeded` or `failed`. A clip that fails, or that our",
          "content checks withhold, is refunded in full. With `image`, the clip starts from that frame and the",
          "prompt describes the motion. Send an `Idempotency-Key` header to make a retry safe: a repeat answers",
          "`200` with the job already paid for.",
        ].join(" "),
        parameters: [
          {
            name: "Idempotency-Key",
            in: "header",
            required: false,
            schema: { type: "string", maxLength: 255 },
            description: "Any unique string per intended clip; a repeat returns the same job without paying again.",
          },
        ],
        requestBody: jsonBody("CreateVideoBody"),
        responses: {
          "202": jsonResponse("Queued and paid for.", "Video"),
          "200": jsonResponse("A repeat of a request already made: the same job.", "Video"),
          "400": errorResponse("Invalid body, a start image that is not yours, or a mode not on sale yet."),
          "402": errorResponse("Not enough credit."),
          "403": errorResponse("Video is not available on this account yet."),
          "503": errorResponse("Video is paused for the rest of the day; Retry-After says until when."),
          ...commonErrors,
        },
      },
      get: {
        tags: ["Videos"],
        operationId: "listVideos",
        summary: "List clips",
        description: "Your clips, newest first. Media URLs are signed and expire; fetch again for fresh ones.",
        parameters: queryParams(listQuery),
        responses: { "200": { description: "A page of clips." }, ...commonErrors },
      },
    },
    "/v1/videos/{id}": {
      parameters: idParam,
      get: {
        tags: ["Videos"],
        operationId: "getVideo",
        summary: "Fetch a clip",
        description: "Poll until `status` is `succeeded` or `failed`. On success, `video.url` is a signed MP4 URL.",
        responses: {
          "200": jsonResponse("The clip.", "Video"),
          "404": errorResponse("No such clip, or it belongs to another account."),
          ...commonErrors,
        },
      },
      delete: {
        tags: ["Videos"],
        operationId: "deleteVideo",
        summary: "Cancel or delete a clip",
        description: "Cancels a clip still `queued` (refunded), or deletes a finished one and its media. A clip already rendering returns 409.",
        responses: {
          "200": { description: "Canceled or deleted." },
          "404": errorResponse("No such clip."),
          "409": errorResponse("Rendering now; it cannot be stopped."),
          ...commonErrors,
        },
      },
    },
    "/v1/videos/presets": {
      get: {
        tags: ["Videos"],
        operationId: "listCameraPresets",
        summary: "List camera moves",
        description: "The camera moves a clip can start with. Pass an `id` as `preset`.",
        responses: { "200": { description: "The presets." }, ...commonErrors },
      },
    },
  };
}

