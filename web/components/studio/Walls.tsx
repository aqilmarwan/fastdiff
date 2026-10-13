"use client";

import { X } from "lucide-react";

import { signInAction } from "@/app/(console)/actions";
import { ProviderIcon } from "@/components/console/ProviderIcon";
import { Button, FOCUS_RING, LinkButton } from "@/components/ui";
import { PROVIDERS, PROVIDER_LABELS } from "@/lib/auth/providers";
import { FREE } from "@/lib/pricing/config";

import type { Blocker } from "./useStudio";

/**
 * What stands between a person and their next image, at the moment it does.
 *
 * The signup wall appears when a visitor's free images run out -- the moment
 * they most want another -- and leads with what they keep, not with what they
 * lack: the images they just made move into the new account (claimVisitor), and
 * the welcome bonus is waiting. Sign-in returns to the studio.
 */
export function SignupWall({ message, onDismiss }: { message?: string; onDismiss?: () => void }) {
  return (
    <section aria-labelledby="signup-wall" className="relative bg-primary p-6 text-on-primary sm:p-8">
      {onDismiss ? (
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss"
          className={`absolute top-3 right-3 p-1 opacity-80 hover:opacity-100 ${FOCUS_RING}`}
        >
          <X size={16} aria-hidden />
        </button>
      ) : null}
      <h2 id="signup-wall" className="display text-4xl sm:text-5xl">
        Keep these. Make {FREE.signupImages} more.
      </h2>
      <p className="mt-3 max-w-lg text-sm opacity-90">
        {message ? `${message} ` : ""}Sign up free: the images you made move into your library, and{" "}
        {FREE.signupImages} images are on us.
      </p>
      <div className="mt-6 flex flex-wrap gap-2">
        {PROVIDERS.map((provider) => (
          <form key={provider} action={signInAction}>
            <input type="hidden" name="provider" value={provider} />
            <input type="hidden" name="callbackUrl" value="/studio" />
            <button
              type="submit"
              className={`inline-flex items-center gap-2 bg-ink px-4 py-2.5 text-sm font-medium text-fg hover:bg-panel ${FOCUS_RING}`}
            >
              <ProviderIcon provider={provider} />
              Continue with {PROVIDER_LABELS[provider]}
            </button>
          </form>
        ))}
      </div>
    </section>
  );
}

/** Out of credit: say so plainly, and the way to more is one click. */
export function TopUpWall({ message, onDismiss }: { message: string; onDismiss: () => void }) {
  return (
    <section aria-labelledby="topup-wall" className="flex flex-wrap items-center gap-4 border border-price/40 bg-price/10 p-5">
      <div className="flex-1">
        <h2 id="topup-wall" className="text-base text-fg">
          Out of credit
        </h2>
        <p className="mt-1 text-sm text-muted">{message}</p>
      </div>
      <LinkButton href="/pricing" variant="primary">
        See plans
      </LinkButton>
      <Button variant="ghost" onClick={onDismiss}>
        Not now
      </Button>
    </section>
  );
}

export function BlockerNotice({ blocker, onDismiss }: { blocker: Blocker; onDismiss: () => void }) {
  if (blocker.kind === "signup") return <SignupWall message={blocker.message} onDismiss={onDismiss} />;
  if (blocker.kind === "topup") return <TopUpWall message={blocker.message} onDismiss={onDismiss} />;
  return (
    <div role="alert" className="flex items-start justify-between gap-4 border border-bad/40 bg-bad/10 p-4 text-sm text-bad">
      {blocker.message}
      <button type="button" onClick={onDismiss} aria-label="Dismiss" className={FOCUS_RING}>
        <X size={16} aria-hidden />
      </button>
    </div>
  );
}
