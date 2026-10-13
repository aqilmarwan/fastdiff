import type { Metadata } from "next";
import { Mail } from "lucide-react";

import { Surface, TextLink } from "@/components/ui";

export const metadata: Metadata = { title: "Check your email", robots: { index: false } };

/**
 * Where a magic-link request lands. Auth.js's own page is unstyled, and this is
 * the moment someone is told to leave the site and come back, so it should look
 * like the place they will come back to.
 */
export default function CheckEmailPage() {
  return (
    <div className="grid min-h-[70vh] place-items-center px-4 py-16">
      <Surface className="w-full max-w-sm p-6">
        <span className="grid size-10 place-items-center bg-primary text-on-primary" aria-hidden>
          <Mail size={18} />
        </span>
        <h1 className="display mt-5 text-4xl">Check your email.</h1>
        <p className="mt-3 text-sm text-muted">
          We sent a sign-in link to the address you entered. It works once and expires in 24 hours. You can close
          this tab.
        </p>
        <p className="mt-5 text-xs text-faint">
          Nothing arrived? Check spam, or <TextLink href="/signin">try again</TextLink>.
        </p>
      </Surface>
    </div>
  );
}
