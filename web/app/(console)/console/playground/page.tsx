import type { Metadata } from "next";

import { Playground } from "@/components/console/Playground";
import { PageHeader } from "@/components/console/ui";

export const metadata: Metadata = { title: "Playground · fastdiff console" };

export default function PlaygroundPage() {
  return (
    <>
      <PageHeader
        title="Playground"
        description="Try a generation through the public API, without writing any code."
      />
      <Playground />
    </>
  );
}
