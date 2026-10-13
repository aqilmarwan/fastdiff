"use server";

/**
 * Sign-in, provider linking, and sign-out.
 *
 * Kept a thin shell over the pure helpers in lib/auth/*: the three test files
 * replace the whole `@/lib/auth` module with `vi.mock`, so any logic living here
 * is untestable without changing all of them. Validation and URL sanitising
 * belong next door, where they are exercised directly.
 */

import { AuthError } from "next-auth";
import { redirect } from "next/navigation";

import { signIn, signOut } from "@/lib/auth";
import { safeCallbackUrl } from "@/lib/auth/callback-url";
import { isProviderId } from "@/lib/auth/providers";

/**
 * Start an OAuth flow. Driven by hidden inputs so the form stays a plain form
 * and carries both the provider and the page the user was originally after.
 */
export async function signInAction(formData: FormData) {
  const provider = formData.get("provider");
  if (!isProviderId(provider)) redirect("/signin?error=Configuration");

  const redirectTo = safeCallbackUrl(formData.get("callbackUrl"));

  try {
    await signIn(provider, { redirectTo });
  } catch (error) {
    // Order matters. signIn's happy path finishes by throwing NEXT_REDIRECT, so
    // a bare catch here would swallow the redirect and break sign-in silently,
    // with nothing in the logs. Handle AuthError, rethrow everything else.
    if (error instanceof AuthError) {
      // Normalised rather than passing error.type through: internal names like
      // MissingSecret have no meaning to a user and no place in a URL.
      redirect("/signin?error=Configuration");
    }
    throw error;
  }
}

/**
 * Attach a second provider to the account already signed in.
 *
 * Same OAuth call, different destination. Auth.js links the incoming account to
 * the current session rather than creating a user, because a database session is
 * present when the callback lands.
 */
/**
 * Email a magic link. The address is checked here, not trusted: a malformed
 * one would otherwise surface as a provider error with nothing useful to say.
 */
export async function emailSignInAction(formData: FormData) {
  const email = String(formData.get("email") ?? "").trim().toLowerCase();
  const redirectTo = safeCallbackUrl(formData.get("callbackUrl"));
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) {
    redirect(`/signin?error=EmailSignin&callbackUrl=${encodeURIComponent(redirectTo)}`);
  }

  const failed = `/signin?error=EmailSignin&callbackUrl=${encodeURIComponent(redirectTo)}`;
  let destination: string;
  try {
    // redirect: false, because Auth.js handles a failed send itself: it
    // redirects to its error page with the generic "Configuration" code, and
    // this action would never see it. Asked for the destination instead, it
    // can tell the check-your-email page from an error and say the right thing.
    destination = await signIn("resend", { email, redirectTo, redirect: false });
  } catch (error) {
    if (error instanceof AuthError) redirect(failed);
    throw error;
  }
  if (new URL(destination, "http://local").searchParams.has("error")) redirect(failed);
  redirect(destination);
}

export async function linkProviderAction(formData: FormData) {
  const provider = formData.get("provider");
  if (!isProviderId(provider)) redirect("/console/settings?error=Configuration");

  try {
    await signIn(provider, { redirectTo: "/console/settings" });
  } catch (error) {
    if (error instanceof AuthError) {
      redirect("/console/settings?error=Configuration");
    }
    throw error;
  }
}

export async function signOutAction() {
  await signOut({ redirectTo: "/" });
}
