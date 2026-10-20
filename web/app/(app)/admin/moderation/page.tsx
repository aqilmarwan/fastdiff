import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { Badge, Button, Field, Input, LinkButton, PageHeader, Panel, Select, Textarea } from "@/components/ui";
import { isAdmin } from "@/lib/admin";
import { auth } from "@/lib/auth";
import { requireActor } from "@/lib/console/session";
import { flaggedEvents, openReports } from "@/lib/repo/reports";

import { recordReportAction, resolveReportAction } from "./actions";

export const metadata: Metadata = { title: "Moderation", robots: { index: false } };
export const dynamic = "force-dynamic";

const when = (date: Date) => date.toISOString().replace("T", " ").slice(0, 16);

/**
 * The founder's moderation view (docs/video-launch-prompt.md, 10.5): what the
 * checks refused or flagged, open reports, and the takedown. A 404 for
 * everyone not in ADMIN_EMAILS.
 */
export default async function ModerationPage() {
  await requireActor("/admin/moderation");
  if (!isAdmin((await auth())?.user?.email)) notFound();
  const [reports, events] = await Promise.all([openReports(), flaggedEvents()]);

  return (
    <div className="mx-auto w-full max-w-5xl px-4 py-10 sm:px-6">
      <PageHeader
        title="Moderation"
        description="Refusals, flags for review, and reports. A takedown removes the content at once and is not refunded."
        action={
          <LinkButton href="/admin/spend" variant="secondary">
            Spend
          </LinkButton>
        }
      />

      <div className="space-y-8">
        <Panel title={`Open reports (${reports.length})`} hint="Likeness and minor reports come down automatically when recorded; resolve them here.">
          {reports.length === 0 ? (
            <p className="text-sm text-muted">No open reports.</p>
          ) : (
            <ul className="divide-y divide-line">
              {reports.map((report) => (
                <li key={report.id} className="py-4">
                  <div className="flex flex-wrap items-center gap-2 text-sm">
                    <Badge tone={report.reason === "minor" || report.reason === "likeness" ? "bad" : "neutral"}>{report.reason}</Badge>
                    <span className="font-mono text-xs text-faint">{when(report.createdAt)}</span>
                    {report.generationId ? <span className="font-mono text-xs text-muted">{report.generationId}</span> : null}
                    {report.reporterEmail ? <span className="text-xs text-muted">from {report.reporterEmail}</span> : null}
                  </div>
                  {report.details ? <p className="mt-2 text-sm text-fg">{report.details}</p> : null}
                  <form action={resolveReportAction} className="mt-3 flex flex-wrap items-end gap-2">
                    <input type="hidden" name="id" value={report.id} />
                    <Input name="resolution" placeholder="What was decided, and why" className="min-w-64 flex-1" aria-label="Resolution" />
                    <Button type="submit" name="action" value="takedown" variant="secondary">
                      Take down
                    </Button>
                    <Button type="submit" name="action" value="dismiss" variant="ghost">
                      Dismiss
                    </Button>
                  </form>
                </li>
              ))}
            </ul>
          )}
        </Panel>

        <Panel title="Record a report" hint="For reports that arrive by email.">
          <form action={recordReportAction} className="grid gap-4 sm:grid-cols-2">
            <Field label="Clip or image id">{(control) => <Input {...control} name="generationId" placeholder="optional" />}</Field>
            <Field label="Reason">
              {(control) => (
                <Select {...control} name="reason" defaultValue="likeness">
                  <option value="likeness">A real person&apos;s likeness</option>
                  <option value="minor">A minor</option>
                  <option value="sexual">Sexual content</option>
                  <option value="violence">Violence</option>
                  <option value="other">Other</option>
                </Select>
              )}
            </Field>
            <Field label="Reporter's email">{(control) => <Input {...control} name="reporterEmail" type="email" placeholder="optional" />}</Field>
            <Field label="Details">{(control) => <Textarea {...control} name="details" rows={2} />}</Field>
            <div className="sm:col-span-2">
              <Button type="submit">Record report</Button>
            </div>
          </form>
        </Panel>

        <Panel title={`Refused and flagged (${events.length})`} hint="The newest hundred. Scores are the classifier's; the version says which model and policy decided." flush>
          {events.length === 0 ? (
            <p className="px-4 py-3 text-sm text-muted">Nothing refused or flagged yet.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs text-faint">
                  <tr>
                    <th className="px-4 py-2 font-normal">When</th>
                    <th className="px-4 py-2 font-normal">What</th>
                    <th className="px-4 py-2 font-normal">Verdict</th>
                    <th className="px-4 py-2 font-normal">Why</th>
                    <th className="px-4 py-2 font-normal">Scores</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {events.map((event) => (
                    <tr key={event.id}>
                      <td className="whitespace-nowrap px-4 py-2 font-mono text-xs text-faint">{when(event.createdAt)}</td>
                      <td className="px-4 py-2 text-muted">{event.subject}</td>
                      <td className="px-4 py-2">
                        <Badge tone={event.verdict === "block" ? "bad" : "neutral"}>{event.verdict}</Badge>
                      </td>
                      <td className="px-4 py-2 text-fg">{event.reason}</td>
                      <td className="px-4 py-2 font-mono text-xs text-muted">
                        {Object.entries(event.scores)
                          .map(([name, value]) => `${name} ${value}`)
                          .join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
