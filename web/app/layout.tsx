import type { Metadata } from "next";
import { Archivo, Geist_Mono, Inter_Tight } from "next/font/google";
import { Analytics } from "@vercel/analytics/next";
import "./globals.css";
import { MotionRoot } from "@/components/media/MotionRoot";
import { BRAND } from "@/lib/brand";

/**
 * The three faces of the Pop editorial direction, all SIL Open Font Licence:
 * Archivo for display at its expanded width (one variable family with a width
 * axis, rather than a second family for headlines), Inter Tight for the
 * interface, Geist Mono for code and ids. Variables only; app/globals.css maps
 * them to --font-display, --font-sans and --font-mono.
 */
const archivo = Archivo({
  variable: "--font-archivo",
  subsets: ["latin"],
  axes: ["wdth"],
  display: "swap",
});

/**
 * Archivo's face alone, without the fallback next/font puts after it. That
 * fallback is sized to Archivo at normal width, but display type runs at 125%:
 * it was 31% narrower, so headlines wrapped on fewer lines until the font
 * arrived and the page jumped (CLS 0.075 on /video, phone, 4G). --font-display
 * (globals.css) follows this face with fallbacks sized to the expanded width.
 * (next/font's adjustFontFallback: false is not honoured by this build.)
 */
const displayFace = archivo.style.fontFamily.split(",")[0].trim();
const interTight = Inter_Tight({ variable: "--font-inter-tight", subsets: ["latin"], display: "swap" });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"], display: "swap" });

export const metadata: Metadata = {
  // Absolute URLs for Open Graph, canonicals and anything else Next resolves
  // relatively. Without it Next falls back to VERCEL_URL -- the per-deployment
  // hostname -- so a shared link's card pointed at a URL that changes every
  // deploy. It reads BRAND.origin so the rename stays a one-line change.
  metadataBase: new URL(BRAND.origin),
  title: {
    default: `${BRAND.name} - the cheapest image you'll make today`,
    template: `%s · ${BRAND.name}`,
  },
  // The fallback for any page without its own: the creator pitch, as on the
  // home page, not the developer one this app started as.
  description: "Make images for a fraction of a cent each, with a receipt for every one.",
  // Only the SVG is declared here: app/favicon.ico is picked up by Next's file
  // convention and already emits its own <link>, so repeating it would just
  // duplicate the tag. /docs is a route handler, never renders through this
  // layout, and wires the same icons up itself.
  icons: {
    icon: { url: "/favicon.svg", type: "image/svg+xml" },
    apple: { url: "/favicon.svg", type: "image/svg+xml" },
  },
};

/**
 * Root layout holds only the document shell. Chrome differs by area -- the
 * public site keeps its marketing nav, the console has its own topbar -- so each
 * route group supplies its own.
 */
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`${archivo.variable} ${interTight.variable} ${geistMono.variable} h-full antialiased`}
      style={{ "--font-display-face": displayFace } as React.CSSProperties}
    >
      <body className="min-h-full flex flex-col">
        <MotionRoot>{children}</MotionRoot>
        <Analytics />
      </body>
    </html>
  );
}
