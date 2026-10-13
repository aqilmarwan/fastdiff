import type { Metadata } from "next";
import { Public_Sans } from "next/font/google";
import { Analytics } from "@vercel/analytics/next";
import "./globals.css";
import { BRAND } from "@/lib/brand";

/**
 * Public Sans, the open (SIL OFL) grotesque fal.ai loads from Google Fonts
 * alongside its own Focal. Focal itself is a licensed typeface they self-host,
 * so it is not something this repo can serve; Public Sans is the part of that
 * pairing that is actually ours to use, and carries the same neutral,
 * slightly-tight grotesque texture.
 *
 * Variable, so 400/500/600/700 all come from one file -- the type system leans
 * on 500 for headings rather than bold, which needs the middle weights present.
 */
const publicSans = Public_Sans({
  variable: "--font-public-sans",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: {
    default: `${BRAND.name} - SDXL inference, honestly measured`,
    template: `%s · ${BRAND.name}`,
  },
  description:
    "An image generation API for SDXL served as prebuilt TensorRT engines. Every response carries the server-measured latency breakdown, throughput and peak VRAM behind it.",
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
    <html lang="en" className={`${publicSans.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">
        {children}
        <Analytics />
      </body>
    </html>
  );
}
