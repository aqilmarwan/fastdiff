/**
 * Validation helpers that turn Zod failures into the standard 400 envelope.
 *
 * `details` carries a flat list of `{ path, message }` rather than Zod's nested
 * tree, because a client rendering field errors wants a lookup, not a walk.
 */

import type { z } from "zod";

import { invalidRequest } from "./errors";

type FieldError = { path: string; message: string };

function fieldErrors(error: z.ZodError): FieldError[] {
  return error.issues.map((issue) => ({
    path: issue.path.join(".") || "(root)",
    message: issue.message,
  }));
}

export async function parseBody<T extends z.ZodType>(
  request: Request,
  schema: T,
): Promise<z.output<T>> {
  let raw: unknown;
  try {
    raw = await request.json();
  } catch {
    throw invalidRequest("Request body must be valid JSON.");
  }

  const result = schema.safeParse(raw);
  if (!result.success) {
    throw invalidRequest("Request body failed validation.", fieldErrors(result.error));
  }
  return result.data;
}

export function parseQuery<T extends z.ZodType>(request: Request, schema: T): z.output<T> {
  const params = Object.fromEntries(new URL(request.url).searchParams.entries());
  const result = schema.safeParse(params);
  if (!result.success) {
    throw invalidRequest("Query parameters failed validation.", fieldErrors(result.error));
  }
  return result.data;
}
