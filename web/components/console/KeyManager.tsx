"use client";

import * as Dialog from "@radix-ui/react-dialog";
import { Check, Copy, KeyRound, Plus, TriangleAlert } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { EmptyState, buttonStyles } from "./ui";

export type KeyRow = {
  id: string;
  name: string;
  prefix: string;
  createdAt: string;
  lastUsedAt: string | null;
  revokedAt: string | null;
};

type ApiError = { error?: { message?: string } };

const relative = (iso: string | null) => {
  if (!iso) return "never";
  const days = Math.floor((Date.now() - new Date(iso).getTime()) / 86_400_000);
  if (days === 0) return "today";
  if (days === 1) return "yesterday";
  if (days < 30) return `${days}d ago`;
  return new Date(iso).toLocaleDateString();
};

/**
 * Mutations go through the public API rather than a server action, so the
 * console exercises the same endpoints third parties do. If `/v1/keys` breaks,
 * this page breaks with it, which is the point.
 */
export function KeyManager({ keys }: { keys: KeyRow[] }) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [creating, setCreating] = useState(false);
  const [created, setCreated] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [revoking, setRevoking] = useState<string | null>(null);

  async function create(event: React.FormEvent) {
    event.preventDefault();
    setCreating(true);
    setError(null);
    try {
      const response = await fetch("/v1/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim() }),
      });
      const body = (await response.json()) as ApiError & { key?: string };
      if (!response.ok) throw new Error(body.error?.message ?? "Could not create the key.");
      setCreated(body.key ?? null);
      setName("");
      router.refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create the key.");
    } finally {
      setCreating(false);
    }
  }

  async function revoke(id: string) {
    setRevoking(id);
    setError(null);
    try {
      const response = await fetch(`/v1/keys/${id}`, { method: "DELETE" });
      if (!response.ok) {
        const body = (await response.json()) as ApiError;
        throw new Error(body.error?.message ?? "Could not revoke the key.");
      }
      router.refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not revoke the key.");
    } finally {
      setRevoking(null);
    }
  }

  function closeDialog(next: boolean) {
    setOpen(next);
    if (!next) {
      // Drop the plaintext from memory as soon as the dialog closes.
      setCreated(null);
      setError(null);
      setCopied(false);
    }
  }

  return (
    <>
      <div className="mb-4 flex justify-end">
        <button type="button" className={buttonStyles.primary} onClick={() => setOpen(true)}>
          <Plus size={15} aria-hidden />
          Create API key
        </button>
      </div>

      {error && !open ? (
        <p role="alert" className="mb-4 rounded-lg border border-bad/30 bg-bad/10 px-3 py-2 text-sm text-bad">
          {error}
        </p>
      ) : null}

      {keys.length === 0 ? (
        <EmptyState
          icon={<KeyRound size={18} aria-hidden />}
          title="No API keys yet"
          description="Create a key to call the API. The secret is shown once, at creation, and cannot be recovered afterwards."
          action={
            <button type="button" className={buttonStyles.primary} onClick={() => setOpen(true)}>
              Create your first key
            </button>
          }
        />
      ) : (
        <ul className="surface divide-y divide-line">
          {keys.map((key) => (
            <li key={key.id} className="flex flex-wrap items-center gap-4 p-4">
              <div className="min-w-0 flex-1">
                <p className="flex items-center gap-2 text-sm text-fg">
                  {key.name}
                  {key.revokedAt ? (
                    <span className="rounded-full border border-line-strong px-2 py-0.5 text-xs text-faint">
                      revoked
                    </span>
                  ) : null}
                </p>
                <p className="mt-0.5 font-mono text-xs text-faint">
                  {key.prefix}&middot;&middot;&middot;&middot; · created {relative(key.createdAt)} ·
                  last used {relative(key.lastUsedAt)}
                </p>
              </div>
              {key.revokedAt ? null : (
                <button
                  type="button"
                  className={buttonStyles.danger}
                  onClick={() => revoke(key.id)}
                  disabled={revoking === key.id}
                >
                  {revoking === key.id ? "Revoking…" : "Revoke"}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      <Dialog.Root open={open} onOpenChange={closeDialog}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[calc(100vw-2rem)] max-w-md -translate-x-1/2 -translate-y-1/2 rounded-xl border border-line bg-panel p-6 shadow-2xl shadow-black/60">
            {created ? (
              <>
                <Dialog.Title className="text-base font-semibold text-fg">
                  Copy your API key
                </Dialog.Title>
                <Dialog.Description className="mt-1 text-sm text-muted">
                  This is the only time it will be shown. Store it somewhere safe before
                  closing this dialog.
                </Dialog.Description>

                <div className="mt-4 flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/10 p-3 text-xs text-warn">
                  <TriangleAlert size={15} className="mt-px shrink-0" aria-hidden />
                  <p>
                    We store only a hash of this key. If you lose it, revoke it and create a
                    new one.
                  </p>
                </div>

                <div className="mt-4 flex items-center gap-2 rounded-lg border border-line bg-ink-2 p-3">
                  <code className="min-w-0 flex-1 break-all font-mono text-xs text-fg">
                    {created}
                  </code>
                  <button
                    type="button"
                    className="shrink-0 rounded-md border border-line p-2 text-muted transition hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
                    aria-label={copied ? "Copied" : "Copy key to clipboard"}
                    onClick={async () => {
                      await navigator.clipboard.writeText(created);
                      setCopied(true);
                    }}
                  >
                    {copied ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />}
                  </button>
                </div>
                <span role="status" aria-live="polite" className="sr-only">
                  {copied ? "Key copied to clipboard" : ""}
                </span>

                <div className="mt-6 flex justify-end">
                  <Dialog.Close className={buttonStyles.primary}>
                    I&rsquo;ve saved it
                  </Dialog.Close>
                </div>
              </>
            ) : (
              <form onSubmit={create}>
                <Dialog.Title className="text-base font-semibold text-fg">
                  Create an API key
                </Dialog.Title>
                <Dialog.Description className="mt-1 text-sm text-muted">
                  Give it a name so you can tell your keys apart later.
                </Dialog.Description>

                <label htmlFor="key-name" className="mt-5 block text-sm text-muted">
                  Name
                </label>
                <input
                  id="key-name"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  required
                  maxLength={64}
                  autoFocus
                  placeholder="production"
                  className="mt-1.5 w-full rounded-lg border border-line bg-ink-2 px-3 py-2 text-sm text-fg placeholder:text-faint focus:border-accent focus:outline-none"
                />

                {error ? (
                  <p role="alert" className="mt-3 text-sm text-bad">
                    {error}
                  </p>
                ) : null}

                <div className="mt-6 flex justify-end gap-2">
                  <Dialog.Close type="button" className={buttonStyles.secondary}>
                    Cancel
                  </Dialog.Close>
                  <button
                    type="submit"
                    className={buttonStyles.primary}
                    disabled={creating || name.trim().length === 0}
                  >
                    {creating ? "Creating…" : "Create key"}
                  </button>
                </div>
              </form>
            )}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </>
  );
}
