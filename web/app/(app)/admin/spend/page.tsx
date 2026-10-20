import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { Badge, LinkButton, PageHeader, Panel } from "@/components/ui";
import { isAdmin } from "@/lib/admin";
import { auth } from "@/lib/auth";
import { requireActor } from "@/lib/console/session";
import { formatSeconds } from "@/lib/pricing/format";
import { videoModeById } from "@/lib/pricing/video";
import { recentAlerts, spendByDay, type ModeDay } from "@/lib/repo/ops";
import { videoSpendTodayUsd } from "@/lib/repo/videos";
import { dailyBreakerUsd } from "@/lib/video/create";
import { videoRollout } from "@/lib/video/service";

export const metadata: Metadata = { title: "Spend", robots: { index: false } };
export const dynamic = "force-dynamic";

const DAYS = 14;
const usd = (value: number) => `$${value.toFixed(value !== 0 && Math.abs(value) < 1 ? 3 : 2)}`;
const sum = (rows: ModeDay[], key: keyof Omit<ModeDay, "mode">) => rows.reduce((total, row) => total + row[key], 0);

/**
 * What video is costing and earning (docs/video-launch-prompt.md, V5): today
 * against the spend breaker, the last two weeks by mode, what moderation
 * refused, and the alerts sent. A 404 for everyone not in ADMIN_EMAILS.
 */
export default async function SpendPage() {
  await requireActor("/admin/spend");
  if (!isAdmin((await auth())?.user?.email)) notFound();
  const [days, todayUsd, alerts] = await Promise.all([spendByDay(DAYS), videoSpendTodayUsd(), recentAlerts(DAYS)]);
  const breaker = dailyBreakerUsd();
  const share = Math.min(1, todayUsd / breaker);
  const all = days.flatMap((day) => day.modes);
  const margin = sum(all, "revenueUsd") - sum(all, "gpuUsd");

  return (
    <div className="mx-auto w-full max-w-5xl px-4 py-10 sm:px-6">
      <PageHeader
        title="Spend"
        description="GPU cost is what each clip reported, at its mode's metered rate; clips in flight count at their estimate, as the breaker counts them."
        action={
          <LinkButton href="/admin/moderation" variant="secondary">
            Moderation
          </LinkButton>
        }
      />

      <div className="space-y-8">
        <Panel
          title="Today"
          hint={`Video is ${videoRollout() === "all" ? "on for everyone signed in" : videoRollout() === "allowlist" ? "on for the allowlist" : "off"}. At the breaker, new clips are refused until midnight UTC.`}
          action={todayUsd >= breaker ? <Badge tone="bad">Paused by the breaker</Badge> : <Badge tone="good">Taking clips</Badge>}
        >
          <p className="flex items-baseline gap-2">
            <span className="display text-5xl tabular-nums">{usd(todayUsd)}</span>
            <span className="text-muted">of the ${breaker.toFixed(0)} daily breaker</span>
          </p>
          <div
            role="meter"
            aria-label="Today's spend against the breaker"
            aria-valuemin={0}
            aria-valuemax={breaker}
            aria-valuenow={Number(todayUsd.toFixed(2))}
            className="mt-4 h-2 w-full bg-panel-2"
          >
            <div className={`h-full ${share >= 1 ? "bg-bad" : share >= 0.8 ? "bg-warn" : "bg-price"}`} style={{ width: `${share * 100}%` }} />
          </div>
        </Panel>

        <Panel
          title={`The last ${DAYS} days`}
          hint={`${sum(all, "made")} clips delivered for ${usd(sum(all, "revenueUsd"))}, on ${usd(sum(all, "gpuUsd"))} of GPU time: ${usd(margin)} over cost. ${usd(sum(all, "refundedUsd"))} refunded.`}
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[46rem] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-line text-xs text-faint">
                  <th scope="col" className="py-2 font-medium">Day</th>
                  <th scope="col" className="py-2 font-medium">Mode</th>
                  <th scope="col" className="py-2 text-right font-medium">Made</th>
                  <th scope="col" className="py-2 text-right font-medium">Failed</th>
                  <th scope="col" className="py-2 text-right font-medium">Withheld</th>
                  <th scope="col" className="py-2 text-right font-medium">GPU time</th>
                  <th scope="col" className="py-2 text-right font-medium">GPU cost</th>
                  <th scope="col" className="py-2 text-right font-medium">Revenue</th>
                  <th scope="col" className="py-2 text-right font-medium">Refunded</th>
                </tr>
              </thead>
              <tbody>
                {days.flatMap((day) =>
                  day.modes
                    .filter((row) => row.made + row.failed + row.withheld + row.canceled + row.inFlight > 0)
                    .map((row, index) => (
                      <tr key={`${day.day}-${row.mode}`} className="border-b border-line">
                        <td className="py-2.5 font-mono text-xs text-muted">{index === 0 ? day.day : ""}</td>
                        <td className="py-2.5 text-fg">
                          {videoModeById(row.mode)?.label ?? row.mode}
                          {row.inFlight ? <span className="ml-2 text-xs text-faint">{row.inFlight} rendering</span> : null}
                        </td>
                        <td className="py-2.5 text-right tabular-nums text-fg">{row.made}</td>
                        <td className={`py-2.5 text-right tabular-nums ${row.failed ? "text-bad" : "text-faint"}`}>{row.failed}</td>
                        <td className="py-2.5 text-right tabular-nums text-muted">{row.withheld}</td>
                        <td className="py-2.5 text-right tabular-nums text-muted">{formatSeconds(row.gpuSeconds)}</td>
                        <td className="py-2.5 text-right tabular-nums text-fg">{usd(row.gpuUsd)}</td>
                        <td className="py-2.5 text-right tabular-nums text-price">{usd(row.revenueUsd)}</td>
                        <td className="py-2.5 text-right tabular-nums text-muted">{usd(row.refundedUsd)}</td>
                      </tr>
                    )),
                )}
              </tbody>
            </table>
            {all.every((row) => row.made + row.failed + row.withheld + row.canceled + row.inFlight === 0) ? (
              <p className="py-4 text-sm text-muted">No clips in the last {DAYS} days.</p>
            ) : null}
          </div>
        </Panel>

        <Panel title="Moderation" hint="Refusals by what was checked, and images flagged for a person to review.">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-line text-xs text-faint">
                <th scope="col" className="py-2 font-medium">Day</th>
                <th scope="col" className="py-2 text-right font-medium">Prompts</th>
                <th scope="col" className="py-2 text-right font-medium">Uploads</th>
                <th scope="col" className="py-2 text-right font-medium">Outputs</th>
                <th scope="col" className="py-2 text-right font-medium">For review</th>
              </tr>
            </thead>
            <tbody>
              {days
                .filter((day) => day.blocks.prompt + day.blocks.upload + day.blocks.output + day.reviews > 0)
                .map((day) => (
                  <tr key={day.day} className="border-b border-line">
                    <td className="py-2.5 font-mono text-xs text-muted">{day.day}</td>
                    <td className="py-2.5 text-right tabular-nums text-fg">{day.blocks.prompt}</td>
                    <td className="py-2.5 text-right tabular-nums text-fg">{day.blocks.upload}</td>
                    <td className="py-2.5 text-right tabular-nums text-fg">{day.blocks.output}</td>
                    <td className="py-2.5 text-right tabular-nums text-fg">{day.reviews}</td>
                  </tr>
                ))}
            </tbody>
          </table>
          {days.every((day) => day.blocks.prompt + day.blocks.upload + day.blocks.output + day.reviews === 0) ? (
            <p className="py-4 text-sm text-muted">Nothing refused or flagged in the last {DAYS} days.</p>
          ) : null}
        </Panel>

        <Panel title="Alerts sent" hint="Each kind at most once a day, to ADMIN_EMAILS, from the hourly check.">
          {alerts.length === 0 ? (
            <p className="text-sm text-muted">None in the last {DAYS} days.</p>
          ) : (
            <ul className="divide-y divide-line">
              {alerts.map((alert) => (
                <li key={alert.id} className="flex flex-wrap items-center gap-3 py-3 text-sm">
                  <Badge tone={alert.kind === "breaker-tripped" || alert.kind === "failures" ? "bad" : "neutral"}>{alert.kind}</Badge>
                  <span className="font-mono text-xs text-faint">{alert.sentAt.toISOString().replace("T", " ").slice(0, 16)} UTC</span>
                  <span className="font-mono text-xs text-muted">
                    {Object.entries(alert.detail)
                      .map(([key, value]) => `${key} ${value}`)
                      .join(" · ")}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>
    </div>
  );
}
