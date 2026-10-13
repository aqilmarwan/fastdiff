/**
 * The app's sections. A plain module, not part of the client nav: the server-
 * rendered bar calls this too, and a function exported from a "use client"
 * module is only a reference on the server -- calling it there throws.
 */
export function appLinks(signedIn: boolean) {
  return signedIn
    ? [
        { href: "/studio", label: "Studio" },
        { href: "/library", label: "Library" },
        { href: "/billing", label: "Billing" },
        { href: "/developers", label: "Developers" },
      ]
    : [
        { href: "/studio", label: "Studio" },
        { href: "/pricing", label: "Pricing" },
        { href: "/docs/getting-started", label: "API" },
      ];
}

