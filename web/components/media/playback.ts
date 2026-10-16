/**
 * Who gets to play video right now (docs/frontend-rebuild-prompt.md, 17.7).
 *
 * At most 4 players on desktop and 2 on phones, ranked by how much of each is
 * on screen; the stage always wins. A player outside the cap shows its
 * poster, and swaps in when another leaves. This is what keeps a feed of
 * thirty loops from decoding thirty videos at once.
 *
 * Plain module state, no React: players register with a callback, and the
 * registry tells each one whether it may play whenever the ranking changes.
 */

type Player = {
  /** Visible area in px^2, 0 when off screen. Updated by the player. */
  area: number;
  stage: boolean;
  allowed: boolean;
  onChange: (allowed: boolean) => void;
};

const players = new Map<symbol, Player>();

function cap(): number {
  return typeof window !== "undefined" && matchMedia("(min-width: 768px)").matches ? 4 : 2;
}

function rerank() {
  const ranked = [...players.entries()]
    .filter(([, player]) => player.area > 0)
    .sort(([, a], [, b]) => Number(b.stage) - Number(a.stage) || b.area - a.area)
    .slice(0, cap())
    .map(([id]) => id);
  const winners = new Set(ranked);
  for (const [id, player] of players) {
    const allowed = winners.has(id);
    if (allowed !== player.allowed) {
      player.allowed = allowed;
      player.onChange(allowed);
    }
  }
}

export function registerPlayer(stage: boolean, onChange: (allowed: boolean) => void) {
  const id = Symbol("player");
  players.set(id, { area: 0, stage, allowed: false, onChange });
  return {
    setArea(area: number) {
      const player = players.get(id);
      if (!player || player.area === area) return;
      player.area = area;
      rerank();
    },
    unregister() {
      players.delete(id);
      rerank();
    },
  };
}
