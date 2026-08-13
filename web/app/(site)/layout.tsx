import { Nav } from "@/components/Nav";

/** Studio and docs: the existing marketing nav and ambient backdrop. */
export default function SiteLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <div className="app-backdrop" />
      <Nav />
      <main className="flex-1">{children}</main>
    </>
  );
}
