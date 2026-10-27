/**
 * How many tokens SDXL's CLIP text encoders read for a prompt
 * (docs/frontend-rebuild-prompt.md, 18.3): the 77-position window, start and
 * end tokens included, past which the rest of the prompt is silently dropped.
 *
 * CLIP's tokenizer (openai/CLIP simple_tokenizer.py, MIT; the same as
 * transformers' CLIPTokenizer): lower-case, split on its pattern, then
 * byte-level BPE with the model's merges. Counting needs only the merges
 * (tests/fixtures/clip-merges.txt.gz, from openai/clip-vit-large-patch14), not
 * the vocabulary. tests/shots.test.ts checks it against counts from the real
 * tokenizer. pipelines/tests/test_shot_prompts.py makes the same check with
 * transformers itself, but CI skips pipelines/tests (its other tests need
 * torch); this one runs with the web tests.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";

const MERGES = gunzipSync(readFileSync(join(import.meta.dirname, "fixtures", "clip-merges.txt.gz")))
  .toString("utf8")
  .split("\n")
  // Line 0 is the version header; CLIP uses the first 49152 - 256 - 2 merges.
  .slice(1, 49152 - 256 - 2 + 1);
const RANKS = new Map(MERGES.map((merge, rank) => [merge, rank]));

/** GPT-2's reversible byte-to-unicode map, which CLIP's BPE runs over. */
const BYTE_TO_CHAR = (() => {
  const printable = [
    ...Array.from({ length: 94 }, (_, i) => 33 + i), // "!" to "~"
    ...Array.from({ length: 12 }, (_, i) => 161 + i), // "¡" to "¬"
    ...Array.from({ length: 82 }, (_, i) => 174 + i), // "®" to "ÿ"
  ];
  const map: string[] = [];
  let extra = 0;
  for (let byte = 0; byte < 256; byte++) {
    map[byte] = String.fromCodePoint(printable.includes(byte) ? byte : 256 + extra++);
  }
  return map;
})();

const PATTERN = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

function bpe(token: string): number {
  let word = [...token.slice(0, -1), `${token.slice(-1)}</w>`];
  while (word.length > 1) {
    let best = -1;
    let bestRank = Infinity;
    for (let i = 0; i < word.length - 1; i++) {
      const rank = RANKS.get(`${word[i]} ${word[i + 1]}`);
      if (rank !== undefined && rank < bestRank) [best, bestRank] = [i, rank];
    }
    if (best < 0) break;
    const [first, second] = [word[best], word[best + 1]];
    const merged: string[] = [];
    for (let i = 0; i < word.length; i++) {
      if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
        merged.push(first + second);
        i++;
      } else merged.push(word[i]);
    }
    word = merged;
  }
  return word.length;
}

/** Tokens CLIP reads for `prompt`, with its start and end tokens: at most 77 are read. */
export function clipTokens(prompt: string): number {
  const text = prompt.replace(/\s+/g, " ").trim().toLowerCase();
  let count = 2;
  for (const [piece] of text.matchAll(PATTERN)) {
    const chars = [...new TextEncoder().encode(piece)].map((byte) => BYTE_TO_CHAR[byte]).join("");
    count += bpe(chars);
  }
  return count;
}
