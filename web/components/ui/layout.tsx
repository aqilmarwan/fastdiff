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
