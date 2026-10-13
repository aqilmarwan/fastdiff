/**
 * Auth.js error codes turned into something a person can act on.
 *
 * Only a fixed set can reach `/signin`. Auth.js classifies errors and collapses
 * anything not client-safe to `Configuration`, so mapping more codes than these
 * would be dead branches. `CredentialsSignin`, `AccountNotLinked` and
 * `WebAuthnVerificationError` belong to sign-in methods we do not offer.
 *
 * `OAuthAccountNotLinked` is the one real users will hit: it fires when someone
 * signs up with one provider and later tries the other with the same email. The
 * copy has to explain the situation and the way out, because otherwise it reads
 * as "the site is broken".
 */

const MESSAGES: Record<string, string> = {
  OAuthAccountNotLinked:
    "An account already exists with this email address. Sign in with the provider you used first, then connect this one from Settings.",
  AccessDenied:
    "That account could not be used to sign in. If you used Google, check the email address on it is verified.",
  OAuthCallbackError:
    "The provider did not finish signing you in. That usually means the request was cancelled or expired. Try again.",
  MissingCSRF: "Your sign-in request expired. Reload the page and try again.",
  Verification: "That sign-in link has expired or was already used. Ask for a new one below.",
  // Set by our own email sign-in action (Auth.js would collapse it to Configuration).
  EmailSignin: "We could not send the sign-in email. Check the address and try again.",
  Configuration:
    "Sign-in is misconfigured on our side. This has been logged; please try again shortly.",
};

const FALLBACK = "Sign-in failed. Please try again.";

/** Returns null when there is no error, so callers can skip the alert entirely. */
export function signInErrorMessage(code: string | undefined | null): string | null {
  if (!code) return null;
  return MESSAGES[code] ?? FALLBACK;
}

/** Exported for the test that asserts every mapped code has bespoke copy. */
export const MAPPED_ERROR_CODES = Object.keys(MESSAGES);
