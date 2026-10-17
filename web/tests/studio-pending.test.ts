/**
 * A tile waiting on a mode whose GPU sleeps (Sharp, gate 2) says it is starting
 * up once the wait is longer than a warm render, and not before.
 */

import { describe, expect, it } from "vitest";

import { pendingLabel, WAKE_AFTER_SECONDS } from "@/components/studio/ImageTile";

describe("a tile waiting for its image", () => {
  it("says Sharp is starting up once it has waited longer than a warm render", () => {
    expect(pendingLabel({ status: "queued", mode: "sharp", sourceId: null }, WAKE_AFTER_SECONDS + 1)).toEqual({
      title: "Sharp is starting up",
      note: "Up to 2 minutes the first time",
    });
  });

  it("says nothing about waking before then", () => {
    expect(pendingLabel({ status: "queued", mode: "sharp", sourceId: null }, 1)).toEqual({ title: "Waiting for a GPU", note: null });
  });

  it("says the same of Fast, whose service also sleeps, once it has waited", () => {
    expect(pendingLabel({ status: "running", mode: "fast", sourceId: null }, 30)).toEqual({
      title: "Fast is starting up",
      note: "Up to 3 minutes the first time",
    });
  });
});

describe("a tile waiting for an upscale", () => {
  it("says it is upscaling, not rendering", () => {
    expect(pendingLabel({ status: "running", mode: null, sourceId: "source" }, 1)).toEqual({ title: "Upscaling", note: null });
    expect(pendingLabel({ status: "running", mode: null, sourceId: "source" }, 30).title).toBe("The upscaler is starting up");
  });
});
