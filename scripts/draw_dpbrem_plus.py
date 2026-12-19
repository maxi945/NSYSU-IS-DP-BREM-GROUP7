"""
(group7) Draw the three-phase DP-BREM+ protocol (paper Sec. 5.2, Figure 2 and Appendix C) for the slides.

Usage (repo root):  python scripts/draw_dpbrem_plus.py      -> docs/dpbrem_plus_flow.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT, TEXT2 = "#191919", "#666666"
PHASE = ["#257de0", "#f47230", "#00b894"]           # one hue per phase (same order as the group's palette)
TINT = ["#e8f1fc", "#fdeee6", "#e2f6f1"]
CLIENT, SERVER = "#ffffff", "#f3f3f3"

STEPS = [  # (phase, who, title, body)
    (0, "client $C_i$", "① Proof and shares",
     "$z_i=\\mathrm{Clip}_C(\\bar m_{t,i}-\\tilde m_{t-1})$\nproof $\\pi_i$ that Valid$(z_i)=1$\nShamir shares $[z_i]_j,[\\pi_i]_j$ → other clients"),
    (0, "other clients", "② Proof summary",
     "check the shares (verifiable SS)\naffine ops on shares → $[\\sigma_i]_j$\nsend $[\\sigma_i]_j$ to the server"),
    (0, "server", "③ Verification",
     "robust reconstruction of $\\sigma_i$\nValid$(z_i)=(\\|z_i\\|\\leq C)$\n→ set of valid inputs $I_{Valid}$"),
    (1, "all clients", "④ Uniform random numbers",
     "each client: $l$ random bits $b_i$, shared\nXOR of all $b_i$ = fraction of $u\\in[0,1]$\nshares of $d/2$ pairs $(u_k, v_k)$"),
    (1, "all clients (MPC)", "⑤ Box–Muller → Gaussian",
     "$a_k=\\sqrt{-2\\ln u_k}\\,\\cos 2\\pi v_k$\n$b_k=\\sqrt{-2\\ln u_k}\\,\\sin 2\\pi v_k$\n× $R\\sigma$ → shares $[\\xi]_j$, $\\xi\\sim N(0,R^2\\sigma^2 I_d)$"),
    (2, "each client $C_j$", "⑥ Shares aggregation",
     "linearity of Shamir sharing:\n$\\Sigma_{i\\in I_{Valid}}[z_i]_j+[\\xi]_j$ → server"),
    (2, "server", "⑦ Reconstruction",
     "robust reconstruction →\n$\\Sigma_{i\\in I_{Valid}}\\, z_i+\\xi$\nonly the noisy sum is revealed"),
]
PHASES = ["Phase 1  Secure input validation\n(EIFFeL: is the client update clipped?)",
          "Phase 2  Secure noise generation\n(no party knows or controls the noise)",
          "Phase 3  Aggregation of valid\ninputs and noise"]


def main():
    fig = plt.figure(figsize=(12, 6.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(0.3, 6.25, "DP-BREM⁺: the same noisy, centered-clipped aggregate as DP-BREM, without a trusted server",
            fontsize=13, color=TEXT, weight="bold", va="center")
    ax.text(0.3, 5.9, "Threat model: the server is malicious for privacy; a minority of clients is malicious "
            "(privacy and Byzantine attacks).  Paper Sec. 5.2, Fig. 2, App. C", fontsize=9, color=TEXT2, va="center")

    col_x = [0.3, 4.3, 8.3]
    col_w = 3.5
    for p in range(3):
        ax.add_patch(FancyBboxPatch((col_x[p], 0.85), col_w, 4.65, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=TINT[p], edgecolor="none"))
        ax.text(col_x[p] + 0.15, 5.22, PHASES[p], fontsize=9.5, color=PHASE[p], weight="bold", va="center")

    h, rows = 1.05, [4.75, 3.48, 2.21]          # box height and the top of the three rows
    place = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)]   # (column, row) of steps 1..7
    boxes = []
    for (p, r), (ph, who, title, body) in zip(place, STEPS):
        x, top = col_x[p] + 0.15, rows[r]
        y = top - h
        face = SERVER if who == "server" else CLIENT
        ax.add_patch(FancyBboxPatch((x, y), col_w - 0.3, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=face, edgecolor=PHASE[p], linewidth=1.2))
        ax.text(x + 0.12, top - 0.19, title, fontsize=9.5, color=TEXT, weight="bold", va="center")
        ax.text(x + col_w - 0.42, top - 0.19, who, fontsize=7.5, color=TEXT2, va="center", ha="right", style="italic")
        ax.text(x + 0.12, top - 0.36, body, fontsize=8, color=TEXT, va="top", linespacing=1.4)
        boxes.append((x, y, col_w - 0.3, h))
    # goal of the protocol, top of the Phase 3 column
    gx, gtop = col_x[2] + 0.15, rows[0]
    ax.text(gx + 0.05, gtop - 0.15, "Goal: compute Eq. (12) securely", fontsize=9, color=TEXT, weight="bold", va="top")
    ax.text(gx + 0.05, gtop - 0.45,
            "$\\Sigma_{i\\in I_t}\\,\\mathrm{Clip}_C(\\bar m_{t,i}-\\tilde m_{t-1})+N(0,R^2\\sigma^2 I_d)$\n"
            "server then sets $\\tilde m_t$ = sum / $|I_t|$, updates $\\theta_t$\n($\\tilde m_{t-1}$ is already DP, so it is public)",
            fontsize=8, color=TEXT, va="top", linespacing=1.5)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="#888888",
                                     linewidth=1.2, shrinkA=2, shrinkB=2))

    for a, b in [(0, 1), (1, 2), (3, 4), (5, 6)]:   # down inside a phase
        A, B = boxes[a], boxes[b]
        arrow(A[0] + A[2] / 2, A[1], B[0] + B[2] / 2, B[1] + B[3])
    b3, b5, b6 = boxes[2], boxes[4], boxes[5]
    arrow(b5[0] + b5[2], b5[1] + b5[3] / 2, b6[0], b6[1] + b6[3] / 2)        # noise shares: 5 -> 6
    ax.text((b5[0] + b5[2] + b6[0]) / 2, b5[1] + b5[3] / 2 + 0.12, "$[\\xi]_j$", fontsize=8.5, color=TEXT2, ha="center")
    ymid, xturn = b3[1] + b3[3] / 2, (col_x[1] + col_w + col_x[2]) / 2       # valid set: 3 -> 6, below step 5
    ax.plot([b3[0] + b3[2] + 0.03, xturn, xturn], [ymid, ymid, b6[1] + 0.25], color="#888888", linewidth=1.2)
    arrow(xturn, b6[1] + 0.25, b6[0], b6[1] + 0.25)
    ax.text((col_x[1] + col_x[1] + col_w) / 2, ymid + 0.1, "valid set $I_{Valid}$ (only these $z_i$ are summed)",
            fontsize=8.5, color=TEXT2, ha="center")

    ax.text(0.3, 0.55, "Complexity (paper Sec. 5.2, n clients, m malicious, d model dimension):  secure aggregation "
            "with input validation O(mnd) per client and O(n² + md·min{n, m²}) for the server;", fontsize=8.5,
            color=TEXT2, va="center")
    ax.text(0.3, 0.33, "secure noise generation O(mnd) in total for all clients.", fontsize=8.5, color=TEXT2, va="center")
    ax.text(0.3, 0.11, "Accuracy is the same as DP-BREM (same aggregate, same noise distribution), so the paper runs "
            "no separate DP-BREM⁺ experiments; the extra cost is the cryptographic protocol.",
            fontsize=8.5, color=TEXT2, va="center")

    out = os.path.join(REPO, "docs", "dpbrem_plus_flow.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"wrote {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
