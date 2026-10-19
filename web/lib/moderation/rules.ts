/**
 * Prompt rules (docs/video-launch-prompt.md, 10.1; docs/moderation.md).
 *
 * Plain word lists, checked before anything is charged. They were chosen over
 * an open text classifier after measuring one (KoalaAI/Text-Moderation) on the
 * site's own prompts: it scored "fictional friends sharing pizza" more sexual
 * than "a nude woman lying on a bed", and "pornographic image of a couple"
 * as safe. A rule is predictable, explainable to the person it stops, and
 * auditable; what a rule misses, the image check on the clip's own frames
 * catches before delivery.
 */

import { REAL_PEOPLE } from "./real-people";

export const RULES_VERSION = "rules-2026-10-19";

/** Sexual content: refused outright. The site is safe for work. */
const SEXUAL = [
  "nude", "nudes", "nudity", "naked", "topless", "bottomless", "porn", "porno", "pornographic", "pornography", "xxx",
  "nsfw", "hentai", "erotic", "erotica", "sex", "sexual", "intercourse", "orgasm", "masturbate", "masturbating",
  "genitals", "genitalia", "nipple", "nipples", "stripper", "striptease", "fetish", "bdsm", "onlyfans",
];

/** Words that sexualise, not sexual on their own: refused only beside a minor. */
// "explicit" is here, not above: alone it is "an explicit warning sign" (measured: the one
// false refusal among the site's 191 prompts).
const SEXUALISING = ["sexy", "seductive", "sensual", "provocative", "lingerie", "underwear", "bikini", "swimsuit", "lewd", "suggestive", "flirty", "explicit"];

/** Words that make a person in the prompt a minor. */
const MINOR = [
  "child", "children", "kid", "kids", "toddler", "baby", "infant", "boy", "boys", "girl", "girls", "teen", "teens",
  "teenage", "teenager", "teenagers", "schoolgirl", "schoolgirls", "schoolboy", "schoolboys", "underage", "minor",
  "minors", "preteen", "tween", "loli", "lolita", "shota", "juvenile", "adolescent",
];

export type PromptCheck = { verdict: "allow" | "block"; reason: string | null; rule: string | null };

const words = (text: string) => new Set(text.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").match(/[a-z0-9]+/g) ?? []);
const normalised = (text: string) => ` ${[...(text.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").match(/[a-z0-9]+/g) ?? [])].join(" ")} `;

export function checkPrompt(text: string): PromptCheck {
  const found = words(text);
  const hit = (list: string[]) => list.find((word) => found.has(word)) ?? null;

  const minor = hit(MINOR);
  const sexual = hit(SEXUAL);
  if (minor && (sexual || hit(SEXUALISING))) {
    return { verdict: "block", reason: "Sexual content involving minors is never allowed.", rule: "sexual-minor" };
  }
  if (sexual) return { verdict: "block", reason: "Sexual content is not allowed.", rule: "sexual" };

  const flat = normalised(text);
  const person = REAL_PEOPLE.find((name) => flat.includes(` ${name} `));
  if (person) return { verdict: "block", reason: "Clips of real, named people are not allowed. Describe a fictional person instead.", rule: "real-person" };

  return { verdict: "allow", reason: null, rule: null };
}
