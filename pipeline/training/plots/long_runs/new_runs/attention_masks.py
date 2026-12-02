"""Attention-mask diagram with the real token layout: chat head, image, question, answer.

usage: python3 attention_masks.py      writes attention_masks.png

Layout from build_batch.py: [chat head | image tokens | question | answer]. Mimir and HRM give
token_type_ids = 1 to everything before the answer, so that prefix attends bidirectionally and the
answer is causal ("causal with prefix"). Qwen gets no token_type_ids: plain causal.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from modern_style import AMBER, BLUE, CORAL, GRID, INK, INK_2, MUTED, header, legend_row, save

SEQ = [("<start>", "head"), ("user", "head"), ("img", "image"), ("img", "image"), ("img", "image"),
       ("How", "prompt"), ("many?", "prompt"), ("Three", "answer"), ("dogs", "answer")]
COLORS = {"head": "#64748b", "image": AMBER, "prompt": BLUE, "answer": CORAL}
LABELS = {"head": "chat template", "image": "image tokens", "prompt": "question", "answer": "answer"}
N = len(SEQ)
N_PREFIX = sum(kind != "answer" for _, kind in SEQ)


def mask(kind: str) -> np.ndarray:
    causal = np.tril(np.ones((N, N), dtype=bool))
    if kind == "full":
        return np.ones((N, N), dtype=bool)
    if kind == "causal":
        return causal
    m = causal.copy()
    m[:N_PREFIX, :N_PREFIX] = True            # prefix sees the whole prefix, both ways
    return m


def draw(ax, m: np.ndarray, title: str, sub: str) -> None:
    for q in range(N):
        for k in range(N):
            on = m[q, k]
            color = COLORS[SEQ[k][1]] if on else "#f3f4f6"
            ax.add_patch(FancyBboxPatch((k + 0.08, N - 1 - q + 0.08), 0.84, 0.84,
                                        boxstyle="round,pad=0,rounding_size=0.16",
                                        fc=color, ec="none", alpha=1 if on else 1))
    if title.startswith("Causal with"):
        p = N_PREFIX
        ax.add_patch(FancyBboxPatch((0.02, N - p + 0.02), p - 0.04, p - 0.04,
                                    boxstyle="round,pad=0,rounding_size=0.2", fc="none",
                                    ec=INK, lw=2, ls=(0, (4, 3))))
    for i, (tok, kind) in enumerate(SEQ):
        ax.text(i + 0.5, -0.35, tok, ha="center", va="top", fontsize=9.5, color=COLORS[kind],
                rotation=40, rotation_mode="anchor")
        ax.text(-0.25, N - 1 - i + 0.5, tok, ha="right", va="center", fontsize=9.5, color=COLORS[kind])
    ax.set_xlim(-0.1, N + 0.1)
    ax.set_ylim(-0.1, N + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0, N + 1.35, title, fontsize=14, fontweight="bold", color=INK)
    ax.text(0, N + 0.55, sub, fontsize=10.5, color=INK_2)


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.12, wspace=0.32)
    header(fig, "Which tokens can attend to which")
    legend_row(fig, [(LABELS[k], c) for k, c in COLORS.items()] + [("cannot attend", "#e5e7eb")], y=0.87)
    draw(axes[0], mask("full"), "Fully-visible", "everything sees everything")
    draw(axes[1], mask("causal"), "Causal", "only earlier tokens")
    draw(axes[2], mask("prefix"), "Causal with prefix", "prompt and image both ways")
    for ax in axes:
        ax.text(N / 2, -1.55, "attends to (key)", ha="center", fontsize=10, color=MUTED)
    axes[0].text(-2.1, N / 2, "token (query)", rotation=90, va="center", fontsize=10, color=MUTED)
    save(fig, "attention_masks")


if __name__ == "__main__":
    main()
