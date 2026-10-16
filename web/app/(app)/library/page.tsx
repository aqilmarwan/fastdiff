import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";

import { FOCUS_RING, LinkButton, PriceTag } from "@/components/ui";
import { auth } from "@/lib/auth";
import { microsToUsd, modeById } from "@/lib/pricing/config";
import type { Actor } from "@/lib/repo/actor";
import { listGenerations } from "@/lib/repo/generations";

export const metadata: Metadata = { title: "Library" };

const PAGE_SIZE = 24;

/**
 * Everything you have made, newest first, as pictures.
 *
 * Tiles load thumbnails from /api/images (never the base64 inline, which made
 * a page of 24 about 30 MB), lazily, so a long library scrolls rather than
 * stalls.
 */
export default async function LibraryPage({ searchParams }: { searchParams: Promise<{ page?: string }> }) {
  const session = await auth();
  if (!session?.user?.id) redirect("/signin?callbackUrl=/library");
  const actor: Actor = { userId: session.user.id, apiKeyId: null, via: "session" };

  const page = Math.max(1, Number((await searchParams).page) || 1);
  const { items, total } = await listGenerations(actor, {
    limit: PAGE_SIZE,
    offset: (page - 1) * PAGE_SIZE,
    sort: "created_at",
    order: "desc",
  });
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="px-5 py-12">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="display text-5xl sm:text-6xl">Library</h1>
          <p className="mt-3 text-muted">
            {total.toLocaleString("en-US")} {total === 1 ? "image" : "images"}, newest first.
          </p>
        </div>
        <LinkButton href="/studio" variant="primary">
          Make more
        </LinkButton>
      </div>

      {items.length === 0 ? (
        <div className="mx-auto max-w-md py-24 text-center">
          <p className="display text-4xl">Nothing here yet.</p>
          <p className="mt-3 text-muted">What you make in the studio, or through the API, lands here with its receipt.</p>
          <LinkButton href="/studio" variant="primary" size="lg" className="mt-8">
            Open the studio
          </LinkButton>
        </div>
      ) : (
        <ul className="mt-10 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
          {items.map((job) => (
            <li key={job.id}>
              <Link href={`/library/${job.id}`} className={`group block ${FOCUS_RING}`}>
                <div className="relative aspect-square overflow-hidden bg-panel">
                  {job.status === "succeeded" ? (
                    // A same-origin thumbnail route, owner-scoped by cookie, so
                    // next/image's optimiser (which fetches without the
                    // viewer's cookies) cannot serve it.
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={`/api/images/${job.id}?w=384`}
                      alt={job.prompt}
                      loading="lazy"
                      decoding="async"
                      width={384}
                      height={384}
                      className="size-full object-cover transition duration-(--duration-slow) ease-editorial group-hover:scale-[1.03]"
                    />
                  ) : (
                    <span className="grid size-full place-items-center p-3 text-center text-xs text-muted">
                      {job.status === "failed"
                        ? job.priceMicros > 0
                          ? "Did not render. Refunded."
                          : "Did not render."
                        : job.status === "canceled"
                          ? "Canceled"
                          : "In progress…"}
                    </span>
                  )}
                  <span className="absolute bottom-2 left-2">
                    {job.priceMicros > 0 ? (
                      <PriceTag usd={microsToUsd(job.priceMicros)} />
                    ) : (
                      <span className="bg-price px-1.5 py-0.5 text-xs font-semibold text-on-price">Free</span>
                    )}
                  </span>
                </div>
                <p className="mt-2 truncate text-sm text-fg">{job.prompt}</p>
                <p className="text-xs text-faint">
                  {(job.mode ? modeById(job.mode)?.label : null) ?? job.variantId} ·{" "}
                  {job.createdAt.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })}
                </p>
              </Link>
            </li>
          ))}
        </ul>
      )}

      {pages > 1 ? (
        <nav aria-label="Pages" className="mt-10 flex items-center justify-between text-sm">
          {page > 1 ? (
            <LinkButton href={`/library?page=${page - 1}`} variant="secondary">
              Newer
            </LinkButton>
          ) : (
            <span />
          )}
          <span className="text-muted tabular-nums">
            Page {page} of {pages}
          </span>
          {page < pages ? (
            <LinkButton href={`/library?page=${page + 1}`} variant="secondary">
              Older
            </LinkButton>
          ) : (
            <span />
          )}
        </nav>
      ) : null}
    </div>
  );
}
