/**
 * Telling the admins when video needs them (docs/video-launch-prompt.md, V5),
 * checked by the hourly cron:
 *
 *   breaker-near     today's GPU spend has passed 80% of the daily breaker;
 *   breaker-tripped  it has reached the breaker, and new clips are refused;
 *   failures         a quarter or more of the last hour's clips failed (at
 *                    least five settled), which is an engine in trouble.
 *
 * Each kind is sent once per UTC day (ops_alerts), to ADMIN_EMAILS. Without
 * email configured or anyone to send to, nothing is claimed, so the alert goes
 * out once both are set.
 */

import { BRAND } from "@/lib/brand";
import { emailConfigured, sendEmail } from "@/lib/email";
import { claimAlert, releaseAlert, settledBetween } from "@/lib/repo/ops";
import { videoSpendTodayUsd } from "@/lib/repo/videos";

import { dailyBreakerUsd } from "./create";

export type Alert = { kind: "breaker-near" | "breaker-tripped" | "failures"; subject: string; lines: string[]; detail: Record<string, number | string> };

/** What is wrong right now, if anything: pure, so it is tested without a clock or a database. */
export function alertsFor({
  spendUsd,
  breakerUsd,
  lastHour,
}: {
  spendUsd: number;
  breakerUsd: number;
  lastHour: { made: number; failed: number };
}): Alert[] {
  const alerts: Alert[] = [];
  const spend = `$${spendUsd.toFixed(2)} of the $${breakerUsd.toFixed(0)} daily breaker`;
  if (spendUsd >= breakerUsd) {
    alerts.push({
      kind: "breaker-tripped",
      subject: "Video is paused: the daily spend breaker tripped",
      lines: [`Video has spent ${spend} today, so new clips are refused until midnight UTC.`, "Raise VIDEO_DAILY_BREAKER_USD and redeploy to resume sooner."],
      detail: { spendUsd: Number(spendUsd.toFixed(4)), breakerUsd },
    });
  } else if (spendUsd >= breakerUsd * 0.8) {
    alerts.push({
      kind: "breaker-near",
      subject: "Video spend is at 80% of today's breaker",
      lines: [`Video has spent ${spend} today. At the breaker, new clips are refused until midnight UTC.`],
      detail: { spendUsd: Number(spendUsd.toFixed(4)), breakerUsd },
    });
  }
  const settled = lastHour.made + lastHour.failed;
  if (settled >= 5 && lastHour.failed / settled >= 0.25) {
    alerts.push({
      kind: "failures",
      subject: `${lastHour.failed} of the last hour's ${settled} clips failed`,
      lines: [
        `${lastHour.failed} of ${settled} clips settled in the last hour failed (withheld clips not counted). Each was refunded.`,
        "Check the video backend's logs and the failed clips' errors on the spend page.",
      ],
      detail: { made: lastHour.made, failed: lastHour.failed },
    });
  }
  return alerts;
}

function alertEmail(alert: Alert, origin: string) {
  const link = `${origin}/admin/spend`;
  return {
    subject: `[${BRAND.name}] ${alert.subject}`,
    text: `${alert.lines.join("\n\n")}\n\n${link}`,
    html: `<!doctype html><html><body style="font-family:Helvetica,Arial,sans-serif;font-size:15px;line-height:1.55">${alert.lines
      .map((line) => `<p>${line}</p>`)
      .join("")}<p><a href="${link}">Open the spend page</a></p></body></html>`,
  };
}

/** Check, and email the admins about anything new today. Returns the kinds sent. */
export async function checkVideoAlerts(now = new Date()): Promise<Alert["kind"][]> {
  const admins = (process.env.ADMIN_EMAILS ?? "").split(",").map((entry) => entry.trim()).filter(Boolean);
  if (!admins.length || !emailConfigured()) return [];
  const [spendUsd, lastHour] = await Promise.all([videoSpendTodayUsd(now), settledBetween(new Date(now.getTime() - 3_600_000), now)]);
  const origin = (process.env.AUTH_URL ?? "").replace(/\/$/, "");
  const sent: Alert["kind"][] = [];
  for (const alert of alertsFor({ spendUsd, breakerUsd: dailyBreakerUsd(), lastHour })) {
    if (!(await claimAlert(alert.kind, alert.detail, now))) continue;
    try {
      await sendEmail({ to: admins, ...alertEmail(alert, origin) });
      sent.push(alert.kind);
    } catch (error) {
      // Not sent: give the day's claim back, so the next hour tries again.
      await releaseAlert(alert.kind, now);
      throw error;
    }
  }
  return sent;
}
