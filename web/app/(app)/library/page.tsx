import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";

import { HoverClip } from "@/components/library/HoverClip";
import { FOCUS_RING, LinkButton, PriceTag } from "@/components/ui";
import { auth } from "@/lib/auth";
import type { Generation } from "@/lib/db/schema";
import { microsToUsd, modeById } from "@/lib/pricing/config";
import { clipSeconds, videoModeById } from "@/lib/pricing/video";
import type { Actor } from "@/lib/repo/actor";
import { listGenerations } from "@/lib/repo/generations";
import { listVideos } from "@/lib/repo/videos";
import { promptWords } from "@/lib/video/presets";
import { videoAllowed } from "@/lib/video/service";
import { videoMedia } from "@/lib/video/urls";

export const metadata: Metadata = { title: "Library" };

const PAGE_SIZE = 24;

/**
 * Everything you have made, newest first, as pictures.
 *
 * Tiles load thumbnails from /api/images (never the base64 inline, which made
 * a page of 24 about 30 MB), lazily, so a long library scrolls rather than
 * stalls. Clips (`?show=clips`) show their posters, signed for this page view
 * like everything in private storage.
 */
export default async function LibraryPage({ searchParams }: { searchParams: Promise<{ page?: string; show?: string }> }) {
  const session = await auth();
  if (!session?.user?.id) redirect("/signin?callbackUrl=/library");
  const actor: Actor = { userId: session.user.id, apiKeyId: null, via: "session" };

  const query = await searchParams;
  const page = Math.max(1, Number(query.page) || 1);
  const range = { limit: PAGE_SIZE, offset: (page - 1) * PAGE_SIZE };
  const [images, clips] = await Promise.all([
    listGenerations(actor, { ...range, sort: "created_at", order: "desc" }),
    listVideos(actor, range),
  ]);
  // The switch appears once there are clips to switch to, or they can be made.
  const withClips = clips.total > 0 || (await videoAllowed(actor));
  const showClips = withClips && query.show === "clips";
  const { items, total } = showClips ? clips : images;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const media = showClips ? await Promise.all(clips.items.map(videoMedia)) : [];
  const href = (next: number) => `/library?${new URLSearchParams({ ...(showClips ? { show: "clips" } : {}), page: String(next) })}`;

  return (
    <div className="px-5 py-12">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="display text-5xl sm:text-6xl">Library</h1>
          <p className="mt-3 text-muted">
            {total.toLocaleString("en-US")} {showClips ? (total === 1 ? "clip" : "clips") : total === 1 ? "image" : "images"}, newest first.
          </p>
        </div>
        <LinkButton href={showClips ? "/studio?tab=video" : "/studio"} variant="primary">
          Make more
        </LinkButton>
      </div>

      {withClips ? (
        <nav aria-label="What to show" className="mt-8 flex gap-1 border-b border-line">
          {[
            ["Images", "/library", !showClips, images.total],
            ["Clips", "/library?show=clips", showClips, clips.total],
          ].map(([label, link, current, count]) => (
            <Link
              key={String(label)}
              href={String(link)}
              aria-current={current ? "page" : undefined}
              className={`-mb-px border-b-2 px-3 py-2.5 text-sm transition ${FOCUS_RING} ${
                current ? "border-fg text-fg" : "border-transparent text-muted hover:text-fg"
              }`}
            >
              {label} <span className="tabular-nums text-faint">{Number(count).toLocaleString("en-US")}</span>
            </Link>
          ))}
        </nav>
      ) : null}

      {items.length === 0 ? (
        <div className="mx-auto max-w-md py-24 text-center">
          <p className="display text-4xl">{showClips ? "No clips yet." : "Nothing here yet."}</p>
          <p className="mt-3 text-muted">What you make in the studio, or through the API, lands here with its receipt.</p>
          <LinkButton href={showClips ? "/studio?tab=video" : "/studio"} variant="primary" size="lg" className="mt-8">
            Open the studio
          </LinkButton>
        </div>
      ) : showClips ? (
        <ul className="mt-10 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {items.map((clip, index) => (
            <li key={clip.id}>
              <ClipTile clip={clip} poster={media[index]?.poster?.url ?? null} video={media[index]?.video?.url ?? null} />
            </li>
          ))}
        </ul>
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
            <LinkButton href={href(page - 1)} variant="secondary">
              Newer
            </LinkButton>
          ) : (
            <span />
          )}
          <span className="text-muted tabular-nums">
            Page {page} of {pages}
          </span>
          {page < pages ? (
            <LinkButton href={href(page + 1)} variant="secondary">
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

/** A clip in the library: its poster in a 16:9 frame (a vertical clip sits in it whole), its state, its price. */
function ClipTile({ clip, poster, video }: { clip: Generation; poster: string | null; video: string | null }) {
  const mode = clip.mode ? videoModeById(clip.mode) : undefined;
  const words = promptWords(clip.prompt, clip.presetId);
  return (
    <Link href={`/library/${clip.id}`} className={`group block ${FOCUS_RING}`}>
      <div className="relative aspect-video overflow-hidden bg-panel">
        {poster ? (
          <HoverClip poster={poster} video={video} alt={words} fit={clip.height > clip.width ? "contain" : "cover"} />
        ) : (
          <span className="grid size-full place-items-center p-3 text-center text-xs text-muted">
            {clip.status === "failed"
              ? clip.priceMicros > 0
                ? "Not made. Refunded."
                : "Not made."
              : clip.status === "canceled"
                ? "Canceled"
                : "Rendering…"}
          </span>
        )}
        {/* What it cost, once it is made: a clip that was not is refunded, and says so. */}
        {clip.status === "succeeded" ? (
          <span className="absolute bottom-2 left-2">
            <PriceTag usd={microsToUsd(clip.priceMicros)} unit="clip" />
          </span>
        ) : null}
        {clip.status === "succeeded" && mode ? (
          <span className="absolute right-2 bottom-2 bg-ink/80 px-1.5 py-0.5 text-xs tabular-nums text-fg">
            {Math.round(clipSeconds(mode))} s
          </span>
        ) : null}
      </div>
      <p className="mt-2 truncate text-sm text-fg">{words}</p>
      <p className="text-xs text-faint">
        {mode?.label ?? clip.mode} · {clip.format} ·{" "}
        {clip.createdAt.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })}
      </p>
    </Link>
  );
}
