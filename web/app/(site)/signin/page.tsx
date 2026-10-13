import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { signInAction } from "@/app/(console)/actions";
import { ProviderIcon } from "@/components/console/ProviderIcon";
import { Alert, Button, Surface } from "@/components/ui";
import { auth } from "@/lib/auth";
import { safeCallbackUrl } from "@/lib/auth/callback-url";
import { signInErrorMessage } from "@/lib/auth/errors";
import { PROVIDERS, PROVIDER_LABELS } from "@/lib/auth/providers";
import { BRAND } from "@/lib/brand";

export const metadata: Metadata = {
  title: "Sign in",
  description: `Sign in to the ${BRAND.name} console to manage API keys and generations.`,
};

export default async function SignInPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string; callbackUrl?: string }>;
}) {
  const { error, callbackUrl } = await searchParams;
  const session = await auth();
  const target = safeCallbackUrl(callbackUrl);

  if (session?.user) {
    // Honour the callback rather than always landing on /console. The models
    // cards on the public site link here with
    // ?callbackUrl=/console/playground?variant=<id>, and anyone already signed
    // in would otherwise be dumped on the overview with their choice silently
    // dropped -- which is every visit after the first.
    //
    // `target` is the validated value, never the raw query param: this is a
    // redirect built from attacker-controlled input, so it goes through
    // safeCallbackUrl for the same reason the sign-in form does.
    //
    // The exception is a failed provider link. Auth.js routes that error to
    // `pages.signIn`, so following the callback here would swallow it and
    // Settings would look like nothing had happened.
    redirect(error ? `/console/settings?error=${encodeURIComponent(error)}` : target);
  }

  const message = signInErrorMessage(error);

  /*
   * `grid place-items-center`, not `flex min-h-full flex-1`. This page used to
   * sit outside both route groups and so was a direct child of the flex-column
   * <body>, where flex-1 meant something. Inside (site) the layout's <main> is
   * that child instead, and flex-1 here quietly stops centring anything -- the
   * card just rides to the top of the viewport. Nothing errors; it only looks
   * wrong. The grid does not depend on what its parent happens to be.
   *
   * Surface stays, deliberately. The marketing site is borderless because it
   * separates prose by whitespace, but this is a form and the doorway to the
   * console, so the frame carries meaning here and previews where you are
   * about to end up. It is the one framed thing on the public site.
   */
  return (
    <div className="grid min-h-[70vh] place-items-center px-4 py-16">
      <div className="w-full max-w-sm">
        <Surface className="p-6">
          <h1 className="text-lg tracking-tight text-fg">
            Sign in to the console
          </h1>
          <p className="mt-1 text-sm text-muted">
            Manage API keys, browse generations, and track usage.
          </p>

          {message ? (
            <Alert className="mt-4">{message}</Alert>
          ) : null}

          <div className="mt-6 space-y-2">
            {PROVIDERS.map((provider) => (
              <form key={provider} action={signInAction}>
                <input type="hidden" name="provider" value={provider} />
                <input type="hidden" name="callbackUrl" value={target} />
                <Button type="submit" block>
                  <ProviderIcon provider={provider} />
                  Continue with {PROVIDER_LABELS[provider]}
                </Button>
              </form>
            ))}
          </div>

          <p className="mt-5 text-xs leading-relaxed text-faint">
            No password to store, reset, or lose. We read your name, email address and
            avatar, nothing else. One account per email address: if you already signed up
            with one provider, use that one and connect the other from Settings.
          </p>
        </Surface>
      </div>
    </div>
  );
}
