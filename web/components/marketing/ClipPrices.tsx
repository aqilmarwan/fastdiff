import { FOCUS_RING, Price } from "@/components/ui";
import { microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd, formatDay, formatPercent } from "@/lib/pricing/format";
import { VIDEO_MODES, VIDEO_TASKS, videoSaving, type VideoTask } from "@/lib/pricing/video";

const TASK_LABEL: Record<VideoTask, string> = { t2v: "From a prompt", i2v: "From an image" };

/**
 * Each video mode, per clip, against the cheapest seller of the same model at
 * the same size (docs/video-launch-prompt.md, 7.6): the seller named, the
 * source linked, the date it was checked. A saving shows only when it is true.
 */
export function ClipPrices() {
  const rows = VIDEO_MODES.flatMap((mode) => VIDEO_TASKS.map((task) => ({ mode, task, saving: videoSaving(mode, task) })));
  const references = [...new Map(rows.flatMap(({ saving }) => (saving ? [[saving.reference.price.source, saving.reference.price]] : []))).values()];
  const checked = references.map((price) => price.verifiedOn).sort()[0];

  return (
    <>
      <ul className="border-t border-line">
        {rows.map(({ mode, task, saving }) => (
          <li key={`${mode.id}-${task}`} className="grid grid-cols-[1fr_auto] items-baseline gap-x-6 gap-y-1 border-b border-line py-4 sm:grid-cols-[1fr_8rem_12rem_6rem]">
            <p>
              <span className="text-fg">{mode.label}</span> <span className="text-sm text-muted">{TASK_LABEL[task]}</span>
            </p>
            <Price usd={microsToUsd(mode.priceMicros)} unit="clip" className="text-right text-lg font-semibold" />
            <p className="col-span-2 text-sm text-muted sm:col-span-1 sm:text-right">
              {saving ? (
                <>
                  <span className="tabular-nums text-fg">{formatClipUsd(saving.reference.usd)}</span> at {saving.reference.price.competitor}
                </>
              ) : (
                "No current price to compare"
              )}
            </p>
            <p className="col-span-2 text-sm tabular-nums text-price sm:col-span-1 sm:text-right sm:text-lg">
              {saving ? `${formatPercent(saving.fraction)} less` : ""}
            </p>
          </li>
        ))}
      </ul>
      {checked ? (
        <p className="mt-4 text-xs leading-relaxed text-faint">
          Each price is for one five-second clip of the same model at the same resolution, from the seller&rsquo;s public pricing, checked{" "}
          {formatDay(checked)}. Sources:{" "}
          {references.map((price, index) => (
            <span key={price.source}>
              <a href={price.source} target="_blank" rel="noreferrer" className={`underline underline-offset-2 hover:text-muted ${FOCUS_RING}`}>
                {price.competitor} {price.product.split("/").pop()}
              </a>
              {index < references.length - 1 ? ", " : "."}
            </span>
          ))}
        </p>
      ) : null}
    </>
  );
}
