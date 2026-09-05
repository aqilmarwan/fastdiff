import type { Metadata } from "next";
import { Check } from "lucide-react";

import { linkProviderAction, signOutAction } from "@/app/(console)/actions";
import { ProviderIcon } from "@/components/console/ProviderIcon";
import { Alert, Badge, PageHeader, Row, Surface, buttonClass } from "@/components/ui";
import { limits } from "@/lib/api/ratelimit";
import { auth } from "@/lib/auth";
import { signInErrorMessage } from "@/lib/auth/errors";
import { PROVIDERS, PROVIDER_LABELS } from "@/lib/auth/providers";
import { requireActor } from "@/lib/console/session";
import { listConnections } from "@/lib/repo/accounts";

export const metadata: Metadata = { title: "Settings · fastdiff console" };

export default async function SettingsPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string }>;
}) {
  const { error } = await searchParams;
  const actor = await requireActor();
  const session = await auth();
  const user = session?.user;

  const connections = await listConnections(actor);
  const connected = new Set(connections.map((connection) => connection.provider));
  const message = signInErrorMessage(error);

  return (
    <>
      <PageHeader title="Settings" description="Your account and the limits applied to it." />

      <div className="max-w-2xl space-y-6">
        {message ? <Alert>{message}</Alert> : null}

        <Surface className="p-4">
          <h2 className="mb-1 text-sm font-medium text-fg">Account</h2>
          <p className="mb-2 text-xs text-faint">
            Comes from whichever provider you signed in with. Change your name or avatar
            there and it follows here.
          </p>
          <dl className="divide-y divide-line">
            <Row label="Name" value={user?.name ?? "—"} />
            <Row label="Email" value={user?.email ?? "—"} />
            <Row
              label="User ID"
              value={<code className="font-mono text-xs text-muted">{user?.id}</code>}
            />
          </dl>
        </Surface>

        <Surface className="p-4">
          <h2 className="mb-1 text-sm font-medium text-fg">Sign-in methods</h2>
          <p className="mb-3 text-xs text-faint">
            Connect a second provider to sign in either way. Both stay tied to this one
            account, so your keys and generations do not change.
          </p>
          <ul className="divide-y divide-line">
            {PROVIDERS.map((provider) => (
              <li key={provider} className="flex items-center gap-3 py-3">
                <ProviderIcon provider={provider} />
                <span className="flex-1 text-sm text-fg">{PROVIDER_LABELS[provider]}</span>
                {connected.has(provider) ? (
                  <Badge tone="good" mono={false}>
                    <Check size={12} aria-hidden />
                    Connected
                  </Badge>
                ) : (
                  <form action={linkProviderAction}>
                    <input type="hidden" name="provider" value={provider} />
                    <button type="submit" className={buttonClass()}>
                      Connect
                    </button>
                  </form>
                )}
              </li>
            ))}
          </ul>
        </Surface>

        <Surface className="p-4">
          <h2 className="mb-1 text-sm font-medium text-fg">Limits</h2>
          <p className="mb-2 text-xs text-faint">
            Rate limits shape bursts. The monthly quota is what bounds GPU spend.
          </p>
          <dl className="divide-y divide-line">
            <Row label="Rate limit" value={`${limits.perMinute()} requests / minute / key`} />
            <Row
              label="Monthly quota"
              value={`${limits.monthlyQuota().toLocaleString()} generations`}
            />
          </dl>
        </Surface>

        <Surface className="p-4">
          <h2 className="text-sm font-medium text-fg">Session</h2>
          <p className="mt-1 text-xs text-faint">
            Sessions are stored server-side, so signing out ends this session everywhere it
            is active.
          </p>
          <form action={signOutAction} className="mt-4">
            <button type="submit" className={buttonClass()}>
              Sign out
            </button>
          </form>
        </Surface>
      </div>
    </>
  );
}
