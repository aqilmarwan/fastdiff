import type { Metadata } from "next";
import { Check } from "lucide-react";

import { linkProviderAction, signOutAction } from "@/app/actions";
import { ProviderIcon } from "@/components/console/ProviderIcon";
import { Alert, Badge, Button, Panel, Row } from "@/components/ui";
import { limits } from "@/lib/api/ratelimit";
import { auth } from "@/lib/auth";
import { signInErrorMessage } from "@/lib/auth/errors";
import { PROVIDERS, PROVIDER_LABELS } from "@/lib/auth/providers";
import { requireActor } from "@/lib/console/session";
import { listConnections } from "@/lib/repo/accounts";
import { clipEmailsOn } from "@/lib/repo/settings";
import { videoAllowed } from "@/lib/video/service";

import { setClipEmailsAction } from "./actions";

export const metadata: Metadata = { title: "Settings" };

export default async function SettingsPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string }>;
}) {
  const { error } = await searchParams;
  const actor = await requireActor("/settings");
  const session = await auth();
  const user = session?.user;

  const [connections, video, clipEmails] = await Promise.all([listConnections(actor), videoAllowed(actor), clipEmailsOn(actor)]);
  const connected = new Set(connections.map((connection) => connection.provider));
  const message = signInErrorMessage(error);

  return (
    <div className="mx-auto max-w-3xl px-5 py-12">
      <h1 className="display text-5xl sm:text-6xl">Settings</h1>
      <p className="mt-3 mb-10 text-muted">Your account, how you sign in, and the limits applied to it.</p>

      <div className="max-w-2xl space-y-6">
        {message ? <Alert>{message}</Alert> : null}

        <Panel
          title="Account"
          hint="Comes from whichever provider you signed in with. Change your name or avatar there and it follows here."
        >
          <dl className="divide-y divide-line">
            <Row label="Name" value={user?.name ?? "-"} />
            <Row label="Email" value={user?.email ?? "-"} />
            <Row
              label="User ID"
              value={<code className="font-mono text-xs text-muted">{user?.id}</code>}
            />
          </dl>
        </Panel>

        <Panel
          title="Sign-in methods"
          hint="Connect a second provider to sign in either way. Both stay tied to this one account, so your keys and generations do not change."
        >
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
                    <Button type="submit">Connect</Button>
                  </form>
                )}
              </li>
            ))}
          </ul>
        </Panel>

        {video ? (
          <Panel title="Notifications" hint="Clips take a minute or more. Leave the studio while one renders, and hear when it lands.">
            <form action={setClipEmailsAction} className="flex items-center gap-3 py-1">
              <input type="hidden" name="on" value={String(!clipEmails)} />
              <p className="flex-1 text-sm text-fg">
                Email me when a clip is ready
                <span className="block text-xs text-muted">{clipEmails ? `On, to ${user?.email ?? "your email"}.` : "Off."}</span>
              </p>
              <Button type="submit">{clipEmails ? "Turn off" : "Turn on"}</Button>
            </form>
          </Panel>
        ) : null}

        <Panel
          title="Limits"
          hint="Credit is what bounds spending. These stop bursts, and a leaked key draining a balance."
        >
          <dl className="divide-y divide-line">
            <Row label="Rate limit" value={`${limits.perMinute()} requests / minute / key`} />
            <Row
              label="Monthly safety cap"
              value={`${limits.monthlyQuota().toLocaleString()} generations`}
            />
          </dl>
        </Panel>

        <Panel
          title="Session"
          hint="Sessions are stored server-side, so signing out ends this session everywhere it is active."
        >
          <form action={signOutAction}>
            <Button type="submit">Sign out</Button>
          </form>
        </Panel>
      </div>
    </div>
  );
}
