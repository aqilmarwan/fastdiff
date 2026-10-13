/**
 * Console authentication: GitHub and Google OAuth via Auth.js, database sessions.
 *
 * OAuth rather than email/password because this is a developer tool whose
 * audience already has both accounts, and because it means we never store a
 * password, never build a reset flow, and have no credential database worth
 * breaching.
 *
 * Database sessions rather than JWTs so revoking access is immediate: deleting
 * the row signs the user out everywhere, which a signed token cannot do until it
 * expires.
 *
 * ## One account per email address
 *
 * `allowDangerousEmailAccountLinking` is deliberately NOT set, and should not be
 * added without re-reading this. With it, someone signing in via provider B
 * silently inherits the existing account for the same email address. Two things
 * make that worse than it sounds, both verified in @auth/core 0.41.3:
 *
 *   * the linking branch (handle-login.js) checks only the flag -- it never
 *     consults `email_verified`, whatever the docs imply; and
 *   * the GitHub provider picks `emails.find((e) => e.primary) ?? emails[0]`,
 *     ignoring each address's `verified` field entirely.
 *
 * A console session can mint API keys, so a silent link is a silent account
 * takeover with key-minting rights -- and a Google Workspace admin controls every
 * mailbox in their domain. So a second provider on an existing address is
 * refused, and users link providers deliberately from Settings while signed in,
 * where Auth.js attaches the account to the session it already trusts.
 *
 * This governs the *console* only. API consumers authenticate with API keys; see
 * lib/api/keys.ts.
 */

import { DrizzleAdapter } from "@auth/drizzle-adapter";
import NextAuth from "next-auth";
import { cookies } from "next/headers";
import GitHub from "next-auth/providers/github";
import Google from "next-auth/providers/google";
import Resend from "next-auth/providers/resend";

import { emailSignInEnabled, sendSignInEmail } from "./auth/email";
import { getDb } from "./db";
import { accounts, sessions, users, verificationTokens } from "./db/schema";
import { withContext } from "./api/logger";
import { ANON_COOKIE, claimVisitor } from "./repo/anonymous";
import { grantWelcomeBonus } from "./repo/credits";

// Config is a function, not an object, so the adapter is built per request. It
// inspects the handle to detect the dialect, which means it needs the real
// Drizzle instance rather than our lazy proxy -- and resolving that at import
// time would make a database a prerequisite for `next build`.
export const { handlers, auth, signIn, signOut } = NextAuth(() => ({
  adapter: DrizzleAdapter(getDb(), {
    usersTable: users,
    accountsTable: accounts,
    sessionsTable: sessions,
    verificationTokensTable: verificationTokens,
  }),
  // Passed bare: Auth.js derives AUTH_GITHUB_ID / AUTH_GOOGLE_ID and their
  // secrets from each provider's id, so there is nothing to wire by hand.
  providers: [
    GitHub,
    Google,
    // A magic link, for creators without a GitHub or Google account they want
    // to use. Only when configured: lib/auth/email.ts. The key is read from
    // AUTH_RESEND_KEY by the provider itself.
    ...(emailSignInEnabled()
      ? [Resend({ from: process.env.AUTH_EMAIL_FROM, sendVerificationRequest: sendSignInEmail })]
      : []),
  ],
  session: { strategy: "database" },
  pages: { signIn: "/signin", error: "/signin", verifyRequest: "/signin/check-email" },
  events: {
    /**
     * A new account starts with the welcome bonus. Fired once, when the
     * adapter creates the user row; idempotent anyway, keyed on the user id.
     */
    async createUser({ user }) {
      if (user.id) await grantWelcomeBonus(user.id);
    },
    /**
     * Images made before signing up come with you: the visitor's generations
     * move into this account and the visitor token is retired. "Keep these"
     * on the signup wall is this.
     *
     * Best effort. A claim that fails must not fail the sign-in it rode in
     * on; the visitor's images stay where they were and the token stays live,
     * so a later sign-in claims them.
     */
    async signIn({ user }) {
      if (!user.id) return;
      try {
        const jar = await cookies();
        const token = jar.get(ANON_COOKIE)?.value;
        if (!token) return;
        await claimVisitor(token, user.id);
        jar.delete(ANON_COOKIE);
      } catch (error) {
        withContext({ route: "auth.signIn" }).error("claiming visitor generations failed", {
          error: error instanceof Error ? error.message : String(error),
        });
      }
    },
  },
  callbacks: {
    /**
     * Refuse an unverified Google identity outright. Without this, someone could
     * create a user row squatting an address they do not control, which would
     * then block the real owner from signing up with it.
     *
     * Runs before any row is written. Returning false surfaces as
     * `error=AccessDenied`; a distinct code is not available, because Auth.js
     * collapses anything outside its client-safe set to `Configuration`.
     */
    signIn({ account, profile }) {
      if (account?.provider !== "google") return true;
      return profile?.email_verified === true;
    },
    session({ session, user }) {
      // Surface the database id; downstream authorization keys off it.
      session.user.id = user.id;
      return session;
    },
  },
}));
