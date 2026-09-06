/**
 * Page and surface scaffolding.
 *
 * `Surface` is the console's delineated panel. The marketing site deliberately
 * has no equivalent -- it separates by whitespace instead -- so anything here
 * that draws a border belongs to the console side of that split.
 */

import type { ComponentProps, ElementType, ReactNode } from "react";

/**
 * For the cases a component cannot cover: a `<Link>` that should look like a
 * panel, or a className computed elsewhere.
 */
export function surfaceClass(extra = ""): string {
  return `surface ${extra}`.trim();
}

/**
 * A closed set rather than full polymorphism. Every real use is in here, per-tag
 * prop typing stays correct, and callers avoid the notoriously bad error
 * messages that generic `as` machinery produces. Two sites previously bypassed
 * `Surface` entirely by writing `className="surface"` on a `<ul>` and a `<div>`,
 * purely because it was hardcoded to render a `<div>`.
 */
type SurfaceTag = "div" | "section" | "article" | "aside" | "ul" | "ol" | "li" | "form";

export function Surface<T extends SurfaceTag = "div">({
  as,
  className = "",
  ...props
}: { as?: T } & Omit<ComponentProps<T>, "as">) {
  const Tag = (as ?? "div") as ElementType;
  return <Tag className={surfaceClass(className)} {...props} />;
}

/**
 * A titled console panel.
 *
 * `Surface` + `h2` + an optional hint paragraph was written out eight times --
 * four in settings, two in the generation detail page, two in usage -- with
 * three different heading margins (`mb-1`, `mb-2`, `mt-1`) and two different
 * content offsets. Nothing depended on the differences; they were drift.
 *
 * On the console, minimal means fewer distinct visual devices, not fewer
 * borders. Dense data needs edges. What it does not need is four bespoke
 * paddings for what is visibly the same box.
 *
 * `flush` is the only second shape the console actually uses: a hairline-headed
 * box whose body runs to the frame, for a list or table that should not be
 * inset from its own panel.
 */
export function Panel({
  title,
  hint,
  action,
  flush = false,
  className = "",
  children,
}: {
  title: ReactNode;
  hint?: ReactNode;
  action?: ReactNode;
  flush?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <Surface className={flush ? `overflow-hidden ${className}` : `p-4 ${className}`}>
      <div
        className={
          flush
            ? "flex flex-wrap items-baseline justify-between gap-3 border-b border-line px-4 py-3"
            : "flex flex-wrap items-baseline justify-between gap-3"
        }
      >
        <div>
          <h2 className="text-sm font-medium text-fg">{title}</h2>
          {hint ? <p className="mt-1 text-xs text-faint">{hint}</p> : null}
        </div>
        {action}
      </div>
      <div className={flush ? "" : "mt-3"}>{children}</div>
    </Surface>
  );
}

export function PageHeader({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div>
        {/* Weight comes from --font-weight-heading (500). Overriding to 600 here
            is what eight headings used to do, against the token's own comment. */}
        <h1 className="text-2xl text-fg">{title}</h1>
        {description ? <p className="mt-1 text-sm text-muted">{description}</p> : null}
      </div>
      {action}
    </div>
  );
}
