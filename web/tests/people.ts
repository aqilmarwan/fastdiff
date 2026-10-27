/**
 * Who may appear in the site's media (docs/frontend-rebuild-prompt.md, 18.2
 * and 18.13): a fictional person, and the prompt says "fictional", or the
 * cleared public-domain icon the shot reimagines, named in the prompt. Shared
 * by the shot list's tests and the manifest's, so the rule is one rule.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";

export type Icon = {
  id: string;
  name: string;
  kind: string;
  work: string;
  cues: string;
  source: { file: string; page: string; license: string; credit: string };
};

export const ICONS: Icon[] = (
  JSON.parse(readFileSync(join(import.meta.dirname, "..", "scripts", "media", "icons.json"), "utf8")) as { icons: Icon[] }
).icons;

/** Words that put a person in frame. */
export const PERSON =
  /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder|potter|king|queen|farmer|wife)\b/i;

/** The icon's name as a prompt says it: "The Great Wave off Kanagawa" may be "Great Wave off Kanagawa". */
export const namesIcon = (prompt: string, icon: Icon) => prompt.toLowerCase().includes(icon.name.replace(/^The /, "").toLowerCase());

/** Whether everyone a prompt puts in frame is fictional, or the named icon it reimagines. */
export function peopleCleared(prompt: string, iconId?: string): boolean {
  if (!PERSON.test(prompt) || /silhouette/.test(prompt) || /\bfictional\b/.test(prompt)) return true;
  const icon = ICONS.find((each) => each.id === iconId);
  return Boolean(icon && namesIcon(prompt, icon));
}
