import type { Metadata } from "next";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { notFound } from "next/navigation";
import { Images, Plus, Trash2 } from "lucide-react";

import { Logo, Mark } from "@/components/brand/Logo";
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Field,
  IconButton,
  Input,
  LinkButton,
  ListRow,
  ListSkeleton,
  Metric,
  PageHeader,
  Panel,
  PendingState,
  PrecisionBadge,
  Price,
  PriceTag,
  Range,
  Receipt,
  ReceiptChip,
  Row,
  Select,
  Skeleton,
  Spinner,
  StatTile,
  StatusBadge,
  Surface,
  TextLink,
  Textarea,
  type BadgeTone,
} from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { brandLabEnabled } from "@/lib/brand-lab/enabled";
import { contrastRatio } from "@/lib/color/contrast";
import { savingAgainstMarket } from "@/lib/pricing/market";

/**
 * The production design system, every primitive in every state.
 *
 * P0's acceptance bar: nothing in components/ui/ ships without being seen here
 * first, in each state it can be in. Rendered with the real tokens from
 * app/globals.css -- unlike the direction pages beside it, which each carry
 * their own palette -- and the swatches read their values straight out of
 * that file, so this page cannot show a colour the site does not use.
 *
 * Gated like the rest of the lab: production builds 404 without BRAND_LAB=1.
 */

export function generateMetadata(): Metadata {
  if (!brandLabEnabled()) return {};
  return { title: "Design system · Brand lab", robots: { index: false, follow: false } };
}

function themeTokens(): Record<string, string> {
  const css = readFileSync(join(process.cwd(), "app/globals.css"), "utf8");
  return Object.fromEntries(
    [...css.matchAll(/--color-([a-z0-9-]+):\s*(#[0-9a-f]{3,8})\s*;/gi)].map((m) => [m[1], m[2]]),
  );
}

const SURFACES = ["ink", "ink-2", "panel", "panel-2"];
// Never set directly on a surface: on-colours sit on their fill, and the rules
// are decorative. A contrast range for them would only mislead.
const NO_RANGE = new Set([...SURFACES, "on-primary", "on-price", "line", "line-strong"]);

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-line py-14">
      <h2 className="mb-8 text-sm font-medium uppercase tracking-[0.12em] text-muted">{title}</h2>
      {children}
    </section>
  );
}

function Label({ children }: { children: React.ReactNode }) {
  return <p className="mb-3 text-xs text-faint">{children}</p>;
}

export default function DesignSystemPage() {
  if (!brandLabEnabled()) notFound();

  const tokens = themeTokens();
  // Real data: the saving a FLUX.1-schnell image at an illustrative $0.0014
  // would show today, against the verified market dataset.
  const saving = savingAgainstMarket("flux1-schnell", { width: 1024, height: 1024, steps: 4 }, 0.0014);
  const tones: BadgeTone[] = ["neutral", "quiet", "accent", "good", "warn", "bad", "bf16", "fp16", "int8", "fp8"];

  return (
    <main className="mx-auto max-w-6xl px-6 pb-24">
      <header className="flex items-center justify-between py-8">
        <Logo />
        <span className="text-sm text-muted">
          Design system · <TextLink href="/_brand">Brand lab</TextLink>
        </span>
      </header>

      <h1 className="display max-w-4xl text-7xl">Every piece, every state.</h1>
      <p className="mt-6 max-w-2xl text-lg text-muted">
        Pop editorial, built. Tokens from <code className="font-mono text-fg">app/globals.css</code>, primitives
        from <code className="font-mono text-fg">components/ui</code>. Prices on this page are illustrative; the
        competitor reference on the receipt is real.
      </p>

      <Section title="Mark">
        <div className="flex flex-wrap items-end gap-10">
          <Logo size={40} className="text-3xl" />
          {[64, 32, 24, 16].map((size) => (
            <span key={size} className="flex flex-col items-center gap-2">
              <Mark size={size} />
              <span className="font-mono text-xs text-faint">{size}px</span>
            </span>
          ))}
        </div>
      </Section>

      <Section title="Colour">
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-6">
          {Object.entries(tokens).map(([name, hex]) => {
            const best = Math.max(...SURFACES.map((s) => contrastRatio(hex, tokens[s])));
            const worst = Math.min(...SURFACES.map((s) => contrastRatio(hex, tokens[s])));
            return (
              <div key={name}>
                <div className="aspect-[4/3] border border-line" style={{ background: hex }} />
                <p className="mt-2 text-sm">{name}</p>
                <p className="font-mono text-xs text-faint">{hex}</p>
                {NO_RANGE.has(name) ? null : (
                  <p className="font-mono text-xs text-faint">
                    {worst.toFixed(1)}-{best.toFixed(1)}:1 on surfaces
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </Section>

      <Section title="Type">
        <p className="display text-8xl">{BRAND.name} 42</p>
        <Label>Display: Archivo, expanded, 800</Label>
        <h1 className="mt-6 text-4xl">Interface heading, h1</h1>
        <h2 className="mt-2 text-2xl">Interface heading, h2</h2>
        <h3 className="mt-2 text-lg">Interface heading, h3</h3>
        <p className="mt-4 max-w-2xl">
          Body copy in Inter Tight. More tries per dollar means better results, so the price of every image is shown
          before you make it and on the receipt after.
        </p>
        <p className="mt-2 text-sm text-muted">Muted secondary text.</p>
        <p className="mt-1 text-sm text-faint">Faint de-emphasised text.</p>
        <p className="mt-4 font-mono text-sm">gen_7f3c2a · fd_live_A3kZ9q · POST /v1/generations</p>
        <p className="mt-4 text-3xl tabular-nums">
          <Price usd={0.0014} /> · 1.9s · 67%
        </p>
      </Section>

      <Section title="Buttons">
        {(["primary", "secondary", "danger", "ghost"] as const).map((variant) => (
          <div key={variant} className="mb-6">
            <Label>{variant}</Label>
            <div className="flex flex-wrap items-center gap-3">
              {(["sm", "md", "lg"] as const).map((size) => (
                <Button key={size} variant={variant} size={size}>
                  {variant === "primary" ? "Generate 4 · $0.0056" : `${variant} ${size}`}
                </Button>
              ))}
              <Button variant={variant} disabled>
                Disabled
              </Button>
            </div>
          </div>
        ))}
        <div className="flex flex-wrap items-center gap-4">
          <LinkButton href="/_brand/system" variant="primary">
            <Plus size={15} aria-hidden /> Link button
          </LinkButton>
          <IconButton label="Delete">
            <Trash2 size={15} aria-hidden />
          </IconButton>
          <IconButton label="Delete" outline={false}>
            <Trash2 size={15} aria-hidden />
          </IconButton>
          <span className="text-sm">
            A <TextLink href="/_brand/system">text link</TextLink> inside prose.
          </span>
        </div>
      </Section>

      <Section title="Fields">
        <div className="grid gap-6 sm:grid-cols-2">
          <Field label="Prompt" hint="What to make. Up to 2,000 characters.">
            {(control) => <Textarea {...control} rows={3} defaultValue="a lighthouse at dusk, dramatic sky" />}
          </Field>
          <Field label="Key name" error="A key with this name already exists.">
            {(control) => <Input {...control} defaultValue="production" />}
          </Field>
          <Field label="Mode">
            {(control) => (
              <Select {...control} defaultValue="fast">
                <option value="draft">Draft · $0.0009</option>
                <option value="fast">Fast · $0.0014</option>
                <option value="max">Max · $0.0038</option>
              </Select>
            )}
          </Field>
          <Field label="Seed" hint="Disabled state.">
            {(control) => <Input {...control} disabled defaultValue="48213" />}
          </Field>
          <Field label="Guidance" aside={<span className="font-mono text-sm tabular-nums">6.5</span>}>
            {(control) => <Range {...control} min={0} max={20} step={0.5} defaultValue={6.5} />}
          </Field>
          <Field label="Placeholder">{(control) => <Input {...control} placeholder="blurry, watermark" />}</Field>
        </div>
      </Section>

      <Section title="Badges">
        <div className="flex flex-wrap gap-2">
          {tones.map((tone) => (
            <Badge key={tone} tone={tone}>
              {tone}
            </Badge>
          ))}
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          {["queued", "running", "succeeded", "failed", "canceled"].map((status) => (
            <StatusBadge key={status} status={status} />
          ))}
          {["BF16", "FP16", "INT8", "FP8"].map((precision) => (
            <PrecisionBadge key={precision} precision={precision} />
          ))}
        </div>
      </Section>

      <Section title="Money">
        <div className="grid items-start gap-10 lg:grid-cols-2">
          <div className="space-y-6">
            <div>
              <Label>Price tag</Label>
              <div className="flex gap-3">
                <PriceTag usd={0.0014} />
                <PriceTag usd={0.0056} />
                <PriceTag usd={24} />
              </div>
            </div>
            <div>
              <Label>Inline price and the tile receipt chip</Label>
              <p className="flex items-center gap-4 text-sm">
                Fast mode, <Price usd={0.0014} /> an image <ReceiptChip usd={0.0014} seconds={1.9} />
              </p>
            </div>
            <div>
              <Label>Receipt without a market reference: no saving is claimed</Label>
              <Receipt paidUsd={0.0152} seconds={18.4} images={4} saving={null} lines={[{ label: "Model", value: "sdxl" }]} />
            </div>
          </div>
          <div>
            <Label>Receipt with a saving (real reference, illustrative price)</Label>
            <Receipt
              paidUsd={0.0056}
              seconds={7.6}
              images={4}
              saving={saving}
              lines={[
                { label: "Model", value: "schnell" },
                { label: "Mode", value: "Fast" },
              ]}
            />
          </div>
        </div>
      </Section>

      <Section title="Data">
        <div className="grid gap-3 sm:grid-cols-3">
          <StatTile label="Images this month" value="1,284" hint="3,716 of 5,000 left" />
          <StatTile label="Spent" value="$1.80" />
          <StatTile label="Saved vs market" value="$2.06" hint="Against sourced prices" />
        </div>
        <div className="mt-6 grid gap-6 sm:grid-cols-3">
          <Metric size="sm" label="Total" value="2.93s" />
          <Metric size="md" label="Throughput" value="11.4/s" />
          <Metric size="lg" label="Peak VRAM" value="18.4 GB" />
        </div>
        <Surface className="mt-6 divide-y divide-line">
          <ListRow
            href="/_brand/system"
            accent="fp8"
            title="a lighthouse at dusk, dramatic sky"
            meta="fp8-schnell · 4 steps · 1024×1024"
            trailing={<StatusBadge status="succeeded" />}
          />
          <ListRow
            href="/_brand/system"
            accent="int8"
            title="a snow leopard in falling snow"
            meta="int8-base · 30 steps · 1024×1024"
            trailing={<StatusBadge status="running" />}
          />
        </Surface>
        <Surface className="mt-6 p-4">
          <Row label="Model" value="schnell" />
          <Row label="Seed" value="48213" mono />
        </Surface>
      </Section>

      <Section title="Feedback">
        <div className="grid gap-3 sm:grid-cols-2">
          <Alert tone="bad">The generation failed. It was not charged.</Alert>
          <Alert tone="warn">You have 12 images left this month.</Alert>
          <Alert tone="good">Key created. Copy it now: it is shown once.</Alert>
          <Alert tone="info">Generations run one at a time on each GPU.</Alert>
        </div>
        <div className="mt-6 grid gap-6 lg:grid-cols-3">
          <EmptyState
            icon={<Images size={18} aria-hidden />}
            title="Nothing here yet"
            description="Make your first image and it shows up here with its receipt."
            action={<Button variant="primary">Generate</Button>}
          />
          <ErrorState description="The model catalog did not answer. Try again in a moment." />
          <PendingState title="Waiting for the GPU" description="#2 in line, about 4s." />
        </div>
        <div className="mt-6 flex items-center gap-6">
          <Spinner />
          <Skeleton className="h-6 w-40" />
        </div>
        <div className="mt-6">
          <ListSkeleton rows={2} />
        </div>
      </Section>

      <Section title="Layout">
        <PageHeader title="Page header" description="The title and description every console page opens with." />
        <Panel title="Panel" hint="With a hint" action={<Button size="sm">Action</Button>}>
          <p className="p-4 text-sm text-muted">Panel body.</p>
        </Panel>
      </Section>
    </main>
  );
}
