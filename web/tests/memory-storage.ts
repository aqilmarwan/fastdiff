/**
 * An in-memory private store for tests, with signed URLs that behave like R2's:
 * HMAC-signed, expiring, bound to one key, one method and (for PUT) one content
 * type. A fetch interceptor answers them, so code that PUTs a clip to a
 * presigned URL -- the GPU app, a browser upload -- is exercised exactly as it
 * runs against R2, and a URL used after expiry, for another key or with the
 * wrong type is refused the way R2 refuses it (403).
 */

import { createHmac, timingSafeEqual } from "node:crypto";

import { DEFAULT_EXPIRY_SECONDS, type GetOptions, type ObjectStore, type SignedUrl } from "@/lib/storage";

const ORIGIN = "http://storage.test";
const SECRET = "test-storage-secret";

type Stored = { body: Uint8Array; contentType: string };

function sign(method: string, key: string, expires: number, contentType: string): string {
  return createHmac("sha256", SECRET).update(`${method}\n${key}\n${expires}\n${contentType}`).digest("hex");
}

export class MemoryStore implements ObjectStore {
  readonly objects = new Map<string, Stored>();
  /** Shifts the store's clock, to test expiry. */
  clockOffsetMs = 0;

  private now() {
    return Date.now() + this.clockOffsetMs;
  }

  private signed(method: "GET" | "PUT", key: string, expiresSeconds: number, contentType = "", filename?: string, serveAs?: string): SignedUrl {
    const expires = Math.floor((this.now() + expiresSeconds * 1000) / 1000);
    const url = new URL(`${ORIGIN}/${key}`);
    url.searchParams.set("expires", String(expires));
    url.searchParams.set("sig", sign(method, key, expires, contentType));
    if (filename) url.searchParams.set("filename", filename);
    if (serveAs) url.searchParams.set("type", serveAs);
    return { url: url.toString(), expiresAt: new Date(expires * 1000) };
  }

  async presignPut(key: string, contentType: string, expiresSeconds = DEFAULT_EXPIRY_SECONDS) {
    return this.signed("PUT", key, expiresSeconds, contentType);
  }

  async presignGet(key: string, { expiresSeconds = DEFAULT_EXPIRY_SECONDS, filename, contentType }: GetOptions = {}) {
    return this.signed("GET", key, expiresSeconds, "", filename, contentType);
  }

  async put(key: string, body: Uint8Array, contentType: string) {
    this.objects.set(key, { body, contentType });
  }

  async get(key: string) {
    return this.objects.get(key)?.body ?? null;
  }

  async head(key: string) {
    const object = this.objects.get(key);
    return object ? { bytes: object.body.byteLength, contentType: object.contentType } : null;
  }

  async delete(key: string) {
    this.objects.delete(key);
  }

  async deletePrefix(prefix: string) {
    const keys = [...this.objects.keys()].filter((key) => key.startsWith(prefix));
    for (const key of keys) this.objects.delete(key);
    return keys.length;
  }

  /** Answer a request to one of this store's signed URLs, as R2 would. */
  async handle(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const key = decodeURIComponent(url.pathname.slice(1));
    const expires = Number(url.searchParams.get("expires"));
    const given = url.searchParams.get("sig") ?? "";
    const method = request.method === "HEAD" ? "GET" : request.method;
    const contentType = method === "PUT" ? (request.headers.get("content-type") ?? "") : "";
    const expected = sign(method, key, expires, contentType);
    const valid =
      given.length === expected.length && timingSafeEqual(Buffer.from(given), Buffer.from(expected)) && this.now() / 1000 <= expires;
    if (!valid) return new Response("SignatureDoesNotMatch or expired", { status: 403 });

    if (method === "PUT") {
      await this.put(key, new Uint8Array(await request.arrayBuffer()), contentType);
      return new Response(null, { status: 200 });
    }
    const object = this.objects.get(key);
    if (!object) return new Response("NoSuchKey", { status: 404 });
    const filename = url.searchParams.get("filename");
    return new Response(request.method === "HEAD" ? null : (object.body as BodyInit), {
      status: 200,
      headers: {
        "Content-Type": url.searchParams.get("type") ?? object.contentType,
        "Content-Length": String(object.body.byteLength),
        ...(filename ? { "Content-Disposition": `attachment; filename="${filename}"` } : {}),
      },
    });
  }

  /** Route fetches to this store's origin here; everything else passes through. */
  intercept(realFetch: typeof fetch): typeof fetch {
    return async (input, init) => {
      const request = new Request(input, init);
      if (request.url.startsWith(`${ORIGIN}/`)) return this.handle(request);
      return realFetch(input, init);
    };
  }
}

/** The store every test runs against (installed in tests/setup.ts). */
export const testStore = new MemoryStore();
