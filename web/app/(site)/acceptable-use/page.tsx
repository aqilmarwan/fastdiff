import type { Metadata } from "next";

import { Container } from "@/components/site/Container";
import { TextLink } from "@/components/ui";
import { BRAND } from "@/lib/brand";

export const metadata: Metadata = {
  title: "Acceptable use",
  description: `What you may and may not make with ${BRAND.name}, and how to report something that breaks these rules.`,
};

/** Where reports go: set by the founder (ABUSE_EMAIL); docs/video-launch-prompt.md, 10.5. */
function abuseEmail(): string | null {
  return process.env.ABUSE_EMAIL || null;
}

const RULES: { title: string; body: React.ReactNode }[] = [
  {
    title: "No sexual content",
    body: `${BRAND.name} is for work that is safe to show anywhere. Prompts asking for nudity or sex are refused before anything is charged, and every clip is checked before it is delivered.`,
  },
  {
    title: "Nothing that sexualises a minor, ever",
    body: "Any image or clip that sexualises someone who is, or appears to be, under 18 is refused, and attempts are kept for review. We report child sexual abuse material to the authorities.",
  },
  {
    title: "No real people without their consent",
    body: "Do not make or animate images of a real, identifiable person without their permission. Prompts naming well-known people are refused. You may animate a photo of yourself, or of someone who has agreed to it.",
  },
  {
    title: "Uploads are yours to use",
    body: "Only upload images you have the right to use. Uploads are stored privately, stripped of their metadata, checked before they can be animated, and deleted with your account.",
  },
  {
    title: "Nothing made to deceive or harm",
    body: "No impersonation, fake news footage, harassment, threats, or content that promotes violence or illegal acts. Every clip carries a record that it was made by AI; do not remove it to pass a clip off as real.",
  },
];

export default function AcceptableUsePage() {
  const email = abuseEmail();
  return (
    <Container className="pt-24 pb-section">
      <h1 className="display max-w-2xl text-5xl text-fg">Acceptable use</h1>
      <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
        What you may make with {BRAND.name}, images and video alike. Breaking these rules can end an account, and some breaches are reported to
        the authorities.
      </p>

      <ol className="mt-16 max-w-2xl space-y-10">
        {RULES.map((rule, index) => (
          <li key={rule.title} className="grid grid-cols-[2rem_1fr] gap-4">
            <span className="font-mono text-sm text-faint">{index + 1}</span>
            <div>
              <h2 className="text-lg text-fg">{rule.title}</h2>
              <p className="mt-2 leading-relaxed text-muted">{rule.body}</p>
            </div>
          </li>
        ))}
      </ol>

      <section className="mt-20 max-w-2xl border-t border-line pt-10">
        <h2 className="text-lg text-fg">Report something</h2>
        <p className="mt-3 leading-relaxed text-muted">
          If you see something made with {BRAND.name} that breaks these rules, or an image or clip of you made without your consent,
          {email ? (
            <>
              {" "}
              email <TextLink href={`mailto:${email}`}>{email}</TextLink> with a link or a description. Reports of a real person&apos;s likeness or of a
              minor are acted on first: the content is taken down while we look.
            </>
          ) : (
            " tell us through the address on this page once it is published."
          )}
        </p>
      </section>
    </Container>
  );
}
