import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";

import { signInAction } from "@/app/(console)/actions";
import { ProviderIcon } from "@/components/console/ProviderIcon";
import { Alert, Surface, buttonClass } from "@/components/ui";
import { auth } from "@/lib/auth";
import { safeCallbackUrl } from "@/lib/auth/callback-url";
import { signInErrorMessage } from "@/lib/auth/errors";
import { PROVIDERS, PROVIDER_LABELS } from "@/lib/auth/providers";

export const metadata: Metadata = {
  title: "Sign in · fastdiff",
  description: "Sign in to the fastdiff console to manage API keys and generations.",
};

export default async function SignInPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string; callbackUrl?: string }>;
}) {
  const { error, callbackUrl } = await searchParams;
  const session = await auth();

  if (session?.user) {
    // A signed-in visitor is normally just done. The exception is a failed
    // provider link: Auth.js routes that error to `pages.signIn`, so bouncing
    // unconditionally to /console would swallow it and the Settings page would
    // look like nothing happened.
    redirect(error ? `/console/settings?error=${encodeURIComponent(error)}` : "/console");
  }

  const message = signInErrorMessage(error);
  const target = safeCallbackUrl(callbackUrl);

  return (
    <div className="flex min-h-full flex-1 items-center justify-center px-4 py-16">
      <div className="w-full max-w-sm">
        <Link href="/" className="mb-8 flex items-center justify-center gap-2">
          <span
            aria-hidden
            className="grid size-7 place-items-center rounded-md bg-accent font-mono text-sm font-bold text-ink"
          >
            f
          </span>
          <span className="text-base font-semibold tracking-tight text-fg">fastdiff</span>
        </Link>

        <Surface className="p-6">
          <h1 className="text-lg font-semibold tracking-tight text-fg">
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
                <button type="submit" className={buttonClass({ block: true })}>
                  <ProviderIcon provider={provider} />
                  Continue with {PROVIDER_LABELS[provider]}
                </button>
              </form>
            ))}
          </div>

          <p className="mt-5 text-xs leading-relaxed text-faint">
            No password to store, reset, or lose. We read your name, email address and
            avatar, nothing else. One account per email address: if you already signed up
            with one provider, use that one and connect the other from Settings.
          </p>
        </Surface>

        <p className="mt-6 text-center text-sm text-muted">
          Just looking?{" "}
          <Link href="/docs" className="text-accent underline underline-offset-4 hover:text-fg">
            Read the API docs
          </Link>
        </p>
      </div>
    </div>
  );
}
