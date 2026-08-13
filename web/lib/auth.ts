/**
 * Console authentication: GitHub OAuth via Auth.js, with database sessions.
 *
 * GitHub rather than email/password because this is a developer tool whose
 * audience already has an account, and because it means we never store a
 * password, never build a reset flow, and have no credential database worth
 * breaching.
 *
 * Database sessions rather than JWTs so that revoking access is immediate:
 * deleting the row logs the user out everywhere, which a signed token can't do
 * until it expires.
 *
 * This governs the *console* only. API consumers authenticate with API keys --
 * see lib/api/keys.ts.
 */

import { DrizzleAdapter } from "@auth/drizzle-adapter";
import NextAuth from "next-auth";
import GitHub from "next-auth/providers/github";

import { getDb } from "./db";
import { accounts, sessions, users, verificationTokens } from "./db/schema";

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
  providers: [GitHub],
  session: { strategy: "database" },
  pages: { signIn: "/signin", error: "/signin" },
  callbacks: {
    session({ session, user }) {
      // Surface the database id; downstream authorization keys off it.
      session.user.id = user.id;
      return session;
    },
  },
}));
