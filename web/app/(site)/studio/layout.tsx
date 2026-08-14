import type { Metadata } from "next";
import Link from "next/link";

import { ApiBadge } from "@/components/ApiBadge";

export const metadata: Metadata = {
  title: "Playground · fastdiff",
  description:
    "Try the precision × style variants in the browser before you write a line of API code.",
};

const TABS = [
  { href: "/studio", label: "Studio" },
  { href: "/studio/compare", label: "Compare" },
];

/**
 * Playground chrome.
 *
 * This runs against the inference service directly over SSE, not through `/v1`,
 * which is why it needs no key and why it can fall back to an in-browser mock.
 * The banner says so, because "I generated an image here but my API call 401s"
 * is otherwise a confusing hour.
 */
export default function StudioLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <div className="mx-auto max-w-[1400px] px-5 pt-6">
        <div className="flex flex-wrap items-center gap-3">
          <nav aria-label="Playground" className="flex items-center gap-1 rounded-full border border-line bg-ink-2/60 p-1">
            {TABS.map((tab) => (
              <Link
                key={tab.href}
                href={tab.href}
                className="rounded-full px-3.5 py-1.5 text-[13px] font-medium text-muted transition-colors hover:text-fg"
              >
                {tab.label}
              </Link>
            ))}
          </nav>

          <ApiBadge />

          <p className="ml-auto text-xs text-muted">
            A no-key demo.{" "}
            <Link href="/docs/getting-started" className="text-accent underline underline-offset-4">
              Use the API
            </Link>{" "}
            for anything real.
          </p>
        </div>
      </div>
      {children}
    </>
  );
}
