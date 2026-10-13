/**
 * The three identity directions the founder chooses between (P0, section 5.2 of
 * docs/frontend-rebuild-prompt.md).
 *
 * Data, not markup, so one definition drives both the /_brand showcase and the
 * contrast test: a direction cannot look good in the lab while failing AA,
 * because the pairings below are measured, and the test fails first.
 *
 * Every direction shares the brief's constraints -- dark-first canvas, one
 * brand primary, two expressive accents, a colour reserved for money, tabular
 * numerals -- and differs in what the brand feels like.
 */

import { AA_LARGE, AA_TEXT } from "@/lib/color/contrast";

export type DirectionId = "sticker" | "arcade" | "editorial";

export type Tokens = {
  bg: string;
  surface: string;
  surface2: string;
  line: string;
  fg: string;
  muted: string;
  /** Brand primary: calls to action. */
  primary: string;
  /** Text and icons sitting on `primary`. */
  onPrimary: string;
  /** Reserved for money -- prices, savings, balances. Nothing else wears it. */
  price: string;
  onPrice: string;
  accent1: string;
  accent2: string;
  good: string;
  warn: string;
  bad: string;
};

export type Pairing = {
  fg: keyof Tokens;
  bg: keyof Tokens;
  /** The AA threshold this pairing is used at: body text, or large text / UI. */
  min: typeof AA_TEXT | typeof AA_LARGE;
  use: string;
};

export type Direction = {
  id: DirectionId;
  letter: "A" | "B" | "C";
  name: string;
  concept: string;
  /** What the price colour means in this world. */
  moneyIdea: string;
  receiptIdea: string;
  references: string;
  fonts: { display: string; ui: string; note: string };
  tokens: Tokens;
};

/** Where each colour is used on text, and so what it has to clear. */
export const PAIRINGS: Pairing[] = [
  { fg: "fg", bg: "bg", min: AA_TEXT, use: "body text" },
  { fg: "fg", bg: "surface", min: AA_TEXT, use: "text on panels" },
  { fg: "fg", bg: "surface2", min: AA_TEXT, use: "text on raised panels" },
  { fg: "muted", bg: "bg", min: AA_TEXT, use: "secondary text" },
  { fg: "muted", bg: "surface", min: AA_TEXT, use: "secondary text on panels" },
  { fg: "muted", bg: "surface2", min: AA_TEXT, use: "secondary text on raised panels" },
  { fg: "onPrimary", bg: "primary", min: AA_TEXT, use: "button labels" },
  { fg: "onPrice", bg: "price", min: AA_TEXT, use: "price tags" },
  { fg: "price", bg: "bg", min: AA_TEXT, use: "prices inline" },
  { fg: "price", bg: "surface", min: AA_TEXT, use: "prices on panels" },
  { fg: "primary", bg: "bg", min: AA_LARGE, use: "primary as a UI fill or large display" },
  { fg: "accent1", bg: "bg", min: AA_LARGE, use: "accent shapes and large display" },
  { fg: "accent2", bg: "bg", min: AA_LARGE, use: "accent shapes and large display" },
  { fg: "good", bg: "surface", min: AA_TEXT, use: "success text" },
  { fg: "warn", bg: "surface", min: AA_TEXT, use: "warning text" },
  { fg: "bad", bg: "surface", min: AA_TEXT, use: "error text" },
];

export const DIRECTIONS: Direction[] = [
  {
    id: "sticker",
    letter: "A",
    name: "Sticker shop",
    concept:
      "A corner shop for images. Bold, rounded and a little collaged. Prices are stuck on " +
      "like supermarket stickers, and the receipt prints out of the till.",
    moneyIdea: "Sunflower yellow: the price sticker. Every number you pay or save wears it.",
    receiptIdea: "A paper till receipt with a torn edge, itemised per image.",
    references: "Supermarket price tags, zine collage, Gumroad, Arc browser warmth",
    fonts: {
      display: "Bricolage Grotesque",
      ui: "Inter",
      note: "Both SIL Open Font Licence. Bricolage's optical sizes keep big headlines chunky and small ones readable.",
    },
    tokens: {
      bg: "#15111A",
      surface: "#211B29",
      surface2: "#2B2435",
      line: "#3A3245",
      fg: "#FFF6EA",
      muted: "#BDB2C9",
      primary: "#FF5A36",
      onPrimary: "#1A0E08",
      price: "#FFD43B",
      onPrice: "#1A1400",
      accent1: "#8B6CFF",
      accent2: "#3EE6B8",
      good: "#3EE6B8",
      warn: "#FFB547",
      bad: "#FF7A7A",
    },
  },
  {
    id: "arcade",
    letter: "B",
    name: "Arcade",
    concept:
      "Making images is a game you keep winning. Neon on black, chunky pixel display " +
      "type, counters that tick up, and every batch lands like a combo.",
    moneyIdea: "Coin gold: credits are coins, savings are a high score.",
    receiptIdea: "A score card: images made, coins spent, saved percentage as the high score.",
    references: "Arcade cabinets, Game Boy UI, Teenage Engineering, Higgsfield's energy with more craft",
    fonts: {
      display: "Pixelify Sans",
      ui: "Geist",
      note: "Both SIL Open Font Licence. The pixel face is for display sizes only; Geist carries every sentence.",
    },
    tokens: {
      bg: "#06070B",
      surface: "#0F1119",
      surface2: "#171A26",
      line: "#252A3A",
      fg: "#EAF1FF",
      muted: "#94A0BA",
      primary: "#C8FF1A",
      onPrimary: "#0A0D00",
      price: "#FFC53D",
      onPrice: "#1A1200",
      accent1: "#FF3FA4",
      accent2: "#21E6FF",
      good: "#5CFFA1",
      warn: "#FFC53D",
      bad: "#FF6B8B",
    },
  },
  {
    id: "editorial",
    letter: "C",
    name: "Pop editorial",
    concept:
      "A loud art magazine where the images are the cover story. Huge expanded type, " +
      "saturated colour blocks, and generous full-bleed imagery doing the talking.",
    moneyIdea: "Fresh mint: the colour of money, used like a highlighter on figures.",
    receiptIdea: "A magazine data card: one enormous number, the fine print beneath.",
    references: "Pop magazine covers, Pentagram editorial systems, MSCHF, BFL's image-first restraint",
    fonts: {
      display: "Archivo (expanded width)",
      ui: "Inter Tight",
      note: "Both SIL Open Font Licence. Archivo's width axis gives the poster-wide headlines without a second family.",
    },
    tokens: {
      bg: "#0F0F0F",
      surface: "#1A1A1A",
      surface2: "#242424",
      line: "#333333",
      fg: "#F6F1E7",
      muted: "#B3AC9F",
      primary: "#3D63FF",
      onPrimary: "#FFFFFF",
      price: "#7DF0A0",
      onPrice: "#06200F",
      accent1: "#FF7DC8",
      accent2: "#FFB21E",
      good: "#7DF0A0",
      warn: "#FFB21E",
      bad: "#FF8A8A",
    },
  },
];

export function direction(id: string): Direction | undefined {
  return DIRECTIONS.find((d) => d.id === id);
}
