/**
 * Email sign-in: off until configured, and the link in the email is exactly
 * the link Auth.js made -- escaped for HTML, untouched in the text version.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

import { emailSignInEnabled, sendSignInEmail, signInEmail } from "@/lib/auth/email";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("switching it on", () => {
  it("needs both the key and a from-address", () => {
    vi.stubEnv("AUTH_RESEND_KEY", "");
    vi.stubEnv("AUTH_EMAIL_FROM", "");
    expect(emailSignInEnabled()).toBe(false);
    vi.stubEnv("AUTH_RESEND_KEY", "re_test");
    expect(emailSignInEnabled()).toBe(false);
    vi.stubEnv("AUTH_EMAIL_FROM", "Login <login@example.com>");
    expect(emailSignInEnabled()).toBe(true);
  });
});

describe("the email", () => {
  const url = "https://example.test/api/auth/callback/resend?token=a&email=x%40y.z&callbackUrl=%2Fstudio";

  it("links exactly where Auth.js said, escaped only where HTML needs it", () => {
    const { html, text } = signInEmail(url);
    expect(html).toContain(`href="${url.replace(/&/g, "&amp;")}"`);
    expect(text).toContain(url);
  });

  it("cannot be used to inject markup through the link", () => {
    const { html } = signInEmail('https://example.test/"><script>alert(1)</script>');
    expect(html).not.toContain("<script>");
  });

  it("is sent through Resend with both versions, and fails loudly when refused", async () => {
    const fetch = vi.fn(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetch);
    await sendSignInEmail({ identifier: "a@b.test", url, provider: { apiKey: "re_test", from: "Login <l@x.test>" } });

    const [endpoint, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(endpoint).toBe("https://api.resend.com/emails");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer re_test");
    const body = JSON.parse(String(init.body));
    expect(body).toMatchObject({ from: "Login <l@x.test>", to: "a@b.test" });
    expect(body.html).toBeTruthy();
    expect(body.text).toBeTruthy();

    vi.stubGlobal("fetch", vi.fn(async () => new Response("domain not verified", { status: 403 })));
    await expect(
      sendSignInEmail({ identifier: "a@b.test", url, provider: { apiKey: "re_test", from: "l@x.test" } }),
    ).rejects.toThrow(/403/);
  });
});
