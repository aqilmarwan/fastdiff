import type { Metadata } from "next";

import { Playground } from "@/components/console/Playground";
import { PageHeader } from "@/components/ui";

export const metadata: Metadata = { title: "Playground · fastdiff console" };

/**
 * `?variant=` lets the models page hand a choice straight to the form.
 *
 * Read here rather than with useSearchParams inside Playground: that hook opts
 * the whole subtree into client-side rendering and needs a Suspense boundary
 * around it, which is a lot of machinery for one string. It is only a starting
 * value -- Playground still owns the state, so the dropdown stays free.
 */
export default async function PlaygroundPage({
  searchParams,
}: {
  searchParams: Promise<{ variant?: string }>;
}) {
  const { variant } = await searchParams;

  return (
    <>
      <PageHeader
        title="Playground"
        description="Try a generation through the public API, without writing any code."
      />
      <Playground initialVariantId={variant} />
    </>
  );
}
