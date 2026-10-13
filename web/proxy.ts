import { NextResponse, type NextRequest } from "next/server";

/**
 * Preserves the page a signed-out visitor was actually after.
 *
 * Server components cannot read the request pathname, so `app/(console)/layout.tsx`
 * has no way to build a callback URL: it can only redirect to a bare `/signin`,
 * which lands everyone on the default page regardless of where they were going. This
 * runs earlier, where the URL is still available.
 *
 * **This is not an authorization check.** It asks one question -- "is there a
 * session cookie?" -- and a forged or expired cookie sails straight through. The
 * real gate is `auth()` in the console layout, and the actual security boundary
 * is the owner-scoped repository layer in lib/repo/*, which holds whether or not
 * a request came through here. Deliberately no database round trip, so console
 * navigation does not pay for one on every request.
 *
 * Cookie names come from Auth.js internals (`__Secure-` prefix over HTTPS). If
 * `cookies.sessionToken.name` is ever set in lib/auth.ts, update both.
 *
 * Next 16 renamed middleware to `proxy.ts`; it always runs on the Node runtime.
 */

const SESSION_COOKIES = ["authjs.session-token", "__Secure-authjs.session-token"];

export default function proxy(request: NextRequest) {
  if (SESSION_COOKIES.some((name) => request.cookies.has(name))) {
    return NextResponse.next();
  }

  const url = request.nextUrl;
  const signin = new URL("/signin", url);
  signin.searchParams.set("callbackUrl", url.pathname + url.search);
  return NextResponse.redirect(signin);
}

// The signed-in pages. Each also redirects on its own (they cannot rely on
// this running), but only here is the full requested URL available to carry
// through sign-in.
export const config = { matcher: ["/library/:path*", "/billing", "/developers", "/settings"] };
