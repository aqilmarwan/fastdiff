import type { Metadata } from "next";

import { PageHeader, Surface, buttonStyles } from "@/components/console/ui";
import { signOutAction } from "@/app/(console)/actions";
import { limits } from "@/lib/api/ratelimit";
import { auth } from "@/lib/auth";

export const metadata: Metadata = { title: "Settings · fastdiff console" };

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 py-3 text-sm">
      <dt className="text-muted">{label}</dt>
      <dd className="text-fg">{value}</dd>
    </div>
  );
}

export default async function SettingsPage() {
  const session = await auth();
  const user = session?.user;

  return (
    <>
      <PageHeader title="Settings" description="Your account and the limits applied to it." />

      <div className="max-w-2xl space-y-6">
        <Surface className="p-4">
          <h2 className="mb-1 text-sm font-medium text-fg">Account</h2>
          <p className="mb-2 text-xs text-faint">
            Managed by GitHub. Change your name or avatar there and it follows here.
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
            <button type="submit" className={buttonStyles.secondary}>
              Sign out
            </button>
          </form>
        </Surface>
      </div>
    </>
  );
}
