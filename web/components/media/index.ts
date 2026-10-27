/**
 * The media components (docs/frontend-rebuild-prompt.md, 17.10). Every image or
 * clip on the marketing site and in the studio goes through these, so the
 * motion rules -- posters first, the playback cap, reduced motion, "Pause
 * motion", Save-Data -- hold everywhere without each page re-deciding them.
 */

export { CompareSlider } from "./CompareSlider";
export { Counter } from "./Counter";
export { Feed, FeedTile, receiptLabel, type FeedTab } from "./Feed";
export { MotionMedia } from "./MotionMedia";
export { MotionPrefsOverride, setMotionPaused, useMotionPrefs, type MotionPrefs } from "./motion-prefs";
export { MotionRoot } from "./MotionRoot";
export { NoiseReveal } from "./NoiseReveal";
export { OriginalPoster, originalLabel } from "./OriginalPoster";
export { Parallax } from "./Parallax";
export { PauseMotion } from "./PauseMotion";
export { Poster } from "./Poster";
export { Resolve, ResolveReceipt } from "./Resolve";
export { ResolveReel } from "./ResolveReel";
export { ScrollStory, useChapterProgress, type Chapter } from "./ScrollStory";
