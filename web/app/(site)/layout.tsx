import { Nav } from "@/components/Nav";
import { SkipLink } from "@/components/SkipLink";
import { Footer } from "@/components/site/Footer";
import { preconnectMedia } from "@/lib/media/origin";
import { videoMarketed } from "@/lib/video/service";

/** Public site: landing and docs, with the marketing nav and ambient backdrop. */
export default function SiteLayout({ children }: { children: React.ReactNode }) {
  preconnectMedia();
  return (
    <>
      <SkipLink />
      <Nav video={videoMarketed()} />
      <main id="main" tabIndex={-1} className="flex-1">
        {children}
      </main>
      <Footer video={videoMarketed()} />
    </>
  );
}
