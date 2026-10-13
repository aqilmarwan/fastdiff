import { Archivo, Bricolage_Grotesque, Geist, Geist_Mono, Inter, Inter_Tight, Pixelify_Sans } from "next/font/google";

import "../brand-lab.css";

/**
 * The brand lab: where the founder picks an identity direction.
 *
 * Every candidate face is loaded here and only here, so the lab costs the real
 * site nothing. All seven are SIL Open Font Licence, which matters: whichever
 * direction wins ships its fonts to every visitor.
 *
 * The production gate is in each page, not here. Layouts and pages render in
 * parallel, so a notFound() in this layout still let the page's whole tree --
 * illustrative prices included -- into the 404's RSC payload. Measured, not
 * assumed: the first version of this file leaked exactly that.
 *
 * A component both lab pages render, not a layout.tsx, on purpose: Next 16
 * names a layout under a `%5F` folder "/%5Fbrand" in its dev route types and
 * "/_brand" in its build types, and with both included by tsconfig that broke
 * `pnpm typecheck` for anyone who had run dev and build. No layout, no
 * layout route type to disagree about.
 *
 * The folder is `%5Fbrand` because Next treats `_folders` as private and would
 * not route `/_brand` at all; `%5F` is the documented escape for a URL segment
 * that starts with an underscore.
 */

const bricolage = Bricolage_Grotesque({
  subsets: ["latin"],
  variable: "--font-bricolage",
  axes: ["opsz", "wdth"],
  display: "swap",
});
const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });
const pixelify = Pixelify_Sans({ subsets: ["latin"], variable: "--font-pixelify", display: "swap" });
const geist = Geist({ subsets: ["latin"], variable: "--font-geist", display: "swap" });
const geistMono = Geist_Mono({ subsets: ["latin"], variable: "--font-geist-mono", display: "swap" });
const archivo = Archivo({ subsets: ["latin"], variable: "--font-archivo", axes: ["wdth"], display: "swap" });
const interTight = Inter_Tight({ subsets: ["latin"], variable: "--font-inter-tight", display: "swap" });

export function BrandLabShell({ children }: { children: React.ReactNode }) {
  return (
    <div
      className={[
        bricolage.variable,
        inter.variable,
        pixelify.variable,
        geist.variable,
        geistMono.variable,
        archivo.variable,
        interTight.variable,
      ].join(" ")}
    >
      {children}
    </div>
  );
}
