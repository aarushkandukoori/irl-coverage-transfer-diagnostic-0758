"""Coverage diagnostic for reward transfer in a toy max-entropy IRL setting.

Toy illustration on synthetic data only. Inspired by Tran et al., Scalable
Multi-Task Inverse Reinforcement Learning (arXiv:2610.00758). This script does
not implement any method from that paper. It only measures data coverage.

Two sweeps on a 7 x 7 gridworld with soft-optimal agents.
  A. Temperature sweep, one agent at a time. Reports state coverage of the
     source data, the error of action advantages tau * log pi read off the
     visited states, and the share of target-environment time the agent spends
     on states it never visited in its source data.
  B. Agent-count sweep at a fixed temperature. Reports per-agent coverage
     versus the union over agents, and the off-support share measured against
     each. Union coverage is only data availability. Using other agents' data
     for one agent's reward needs a structural link between agents.

All numbers are computed with the Python standard library only, so no install
is needed. If matplotlib is installed it draws the figure; otherwise a
built-in PNG writer (simple_png.py) draws a plainer version of the same plot.

Run from the repo root with:  python3 src/run_demo.py
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simple_png  # noqa: E402
import toy_mdp as tm  # noqa: E402

# Toy design choices (all specific to this demo).
GAMMA = 0.9
N_TRAJ = 8                       # source episodes per agent
HORIZON = 20                     # steps per episode, also used for target occupancy
N_TAUS = 9
TAUS = [0.02 * 100.0 ** (i / (N_TAUS - 1)) for i in range(N_TAUS)]  # 0.02 .. 2.0, log-spaced
N_AGENTS_A = 32                  # agents in the temperature sweep
FIXED_TAU = 0.1                  # temperature for the agent-count sweep
N_GRID = [1, 2, 4, 8, 16, 32]
REPEATS = 4                      # fresh agent draws per value of N

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")

SRC = tm.make_next_state()               # source environment, open grid
TGT = tm.make_next_state(tm.WALL)        # target environment, wall with one gap


def mean(xs):
    return sum(xs) / len(xs)


def off_support(occ, support):
    """Share of occupancy that falls on states outside `support`."""
    return sum(o for o, v in zip(occ, support) if not v)


def run_agent(reward, tau, rng):
    """Source log-policy, exact target occupancy, sampled source counts, visited mask.

    Target occupancy uses the agent's TRUE reward re-planned in the target
    environment, so it shows where the agent would actually go after the change.
    """
    lp_src = tm.soft_log_policy(reward, SRC, tau, GAMMA)
    lp_tgt = tm.soft_log_policy(reward, TGT, tau, GAMMA)
    occ_tgt = tm.occupancy(lp_tgt, TGT, HORIZON)
    counts = tm.sample_counts(lp_src, SRC, N_TRAJ, HORIZON, rng)
    visited = [sum(row) > 0 for row in counts]
    return lp_src, occ_tgt, counts, visited


def temperature_sweep():
    """Sweep A. The same 32 synthetic agents are re-solved at every temperature."""
    rng = random.Random(0)
    rewards = tm.make_rewards(N_AGENTS_A, rng)
    cov, rmse, off = [], [], []
    for tau in TAUS:
        c_l, r_l, o_l = [], [], []
        for reward in rewards:
            lp_src, occ_tgt, counts, vis = run_agent(reward, tau, rng)
            c_l.append(sum(vis) / tm.N_STATES)
            r_l.append(tm.advantage_rmse(counts, lp_src, tau))
            o_l.append(off_support(occ_tgt, vis))
        cov.append(mean(c_l))
        rmse.append(mean(r_l))
        off.append(mean(o_l))
    return cov, rmse, off


def agent_count_sweep():
    """Sweep B. Per-agent versus pooled coverage as the number of agents grows."""
    rng = random.Random(1)
    keys = ("cov_task", "cov_union", "off_task", "off_union")
    out = {k: [] for k in keys}
    for n in N_GRID:
        acc = {k: [] for k in keys}
        for _ in range(REPEATS):
            rewards = tm.make_rewards(n, rng)
            vis_l, occ_l = [], []
            for reward in rewards:
                _, occ_tgt, _, vis = run_agent(reward, FIXED_TAU, rng)
                vis_l.append(vis)
                occ_l.append(occ_tgt)
            union = [any(v[s] for v in vis_l) for s in range(tm.N_STATES)]
            acc["cov_task"].append(mean([sum(v) / tm.N_STATES for v in vis_l]))
            acc["cov_union"].append(sum(union) / tm.N_STATES)
            acc["off_task"].append(mean([off_support(o, v) for o, v in zip(occ_l, vis_l)]))
            acc["off_union"].append(mean([off_support(o, union) for o in occ_l]))
        for k in keys:
            out[k].append(mean(acc[k]))
    return out


def figure_matplotlib(plt, cov, rmse, off, nsw, path):
    """Two-panel black and white figure, 900 x 552 px at dpi 120."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6), dpi=120)

    ax1.semilogx(TAUS, cov, "ko-", label="state coverage, own data")
    ax1.semilogx(TAUS, off, "ks--", mfc="white", label="target time off own support")
    ax1.set_xlabel("demonstrator temperature tau")
    ax1.set_ylabel("fraction")
    ax1.set_ylim(0, 1.05)
    ax1b = ax1.twinx()
    ax1b.semilogx(TAUS, rmse, "k^:", mfc="gray", label="advantage RMSE (right axis)")
    ax1b.set_ylabel("advantage RMSE on visited states (reward units)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper center")
    ax1.set_title("A. one agent at a time, sweep tau", fontsize=9)

    ax2.plot(N_GRID, nsw["cov_task"], "ko-", label="coverage, own data")
    ax2.plot(N_GRID, nsw["cov_union"], "ko--", mfc="white", label="coverage, union of agents")
    ax2.plot(N_GRID, nsw["off_task"], "ks-", label="target time off own support")
    ax2.plot(N_GRID, nsw["off_union"], "ks--", mfc="white", label="target time off union support")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(N_GRID)
    ax2.set_xticklabels([str(n) for n in N_GRID])
    ax2.set_xlabel("number of agents in the same source environment")
    ax2.set_ylabel("fraction")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=6.5, loc="center right")
    ax2.set_title(f"B. many agents, tau = {FIXED_TAU}", fontsize=9)

    fig.suptitle("Synthetic data, toy gridworld: coverage and reward transfer", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def figure_builtin(cov, rmse, off, nsw, path):
    """Same two panels drawn with the standard-library PNG writer, 900 x 552 px."""
    sp = simple_png
    W, H = 900, 552
    cv = sp.Canvas(W, H)
    cv.text(W / 2, 8, "Synthetic data, toy gridworld: coverage and reward transfer",
            scale=2, align="center")
    frac_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    frac_labels = [f"{t:.1f}" for t in frac_ticks]
    solid, dashed, dotted = None, (6, 4), (2, 3)

    # Panel A: temperature sweep, RMSE on a right-hand axis.
    ax = sp.Axes(cv, (62, 50, 385, 458), (0.016, 2.5), (0.0, 1.05), xlog=True)
    ax.frame()
    tau_ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
    ax.xticks(tau_ticks, [f"{t:g}" for t in tau_ticks])
    ax.yticks(frac_ticks, frac_labels)
    r_top, r_ticks = sp.nice_ticks(max(rmse))
    ax.yticks(r_ticks, [f"{t:g}" for t in r_ticks], right=True, ylim=(0.0, r_top))
    ax.plot(TAUS, cov, "o", sp.BLACK, solid)
    ax.plot(TAUS, off, "s", sp.WHITE, dashed)
    ax.plot(TAUS, rmse, "^", sp.GRAY, dotted, ylim=(0.0, r_top))
    ax.title("A. one agent at a time, sweep tau")
    ax.xlabel("demonstrator temperature tau (log scale)")
    ax.ylabel("fraction")
    ax.ylabel("advantage RMSE on visited states (reward units)", right=True)
    sp.legend(cv, 62, 496, [
        ("state coverage, own data", "o", sp.BLACK, solid),
        ("target time off own support", "s", sp.WHITE, dashed),
        ("advantage RMSE (right axis)", "^", sp.GRAY, dotted),
    ])

    # Panel B: agent-count sweep.
    bx = sp.Axes(cv, (530, 50, 885, 458), (0.8, 40.0), (0.0, 1.05), xlog=True)
    bx.frame()
    bx.xticks(N_GRID, [str(n) for n in N_GRID])
    bx.yticks(frac_ticks, frac_labels)
    bx.plot(N_GRID, nsw["cov_task"], "o", sp.BLACK, solid)
    bx.plot(N_GRID, nsw["cov_union"], "o", sp.WHITE, dashed)
    bx.plot(N_GRID, nsw["off_task"], "s", sp.BLACK, solid)
    bx.plot(N_GRID, nsw["off_union"], "s", sp.WHITE, dashed)
    bx.title(f"B. many agents, tau = {FIXED_TAU}")
    bx.xlabel("number of agents in the same source environment")
    bx.ylabel("fraction")
    sp.legend(cv, 530, 496, [
        ("coverage, own data", "o", sp.BLACK, solid),
        ("coverage, union of agents", "o", sp.WHITE, dashed),
        ("target time off own support", "s", sp.BLACK, solid),
        ("target time off union support", "s", sp.WHITE, dashed),
    ])
    cv.save(path)


def make_figure(cov, rmse, off, nsw, path):
    """Use matplotlib when available, otherwise the built-in PNG writer."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        figure_builtin(cov, rmse, off, nsw, path)
        return "built-in PNG writer (matplotlib not installed)"
    figure_matplotlib(plt, cov, rmse, off, nsw, path)
    return "matplotlib"


def main():
    """Run both sweeps, print a summary, write results.json and figure.png."""
    os.makedirs(OUT_DIR, exist_ok=True)
    cov, rmse, off = temperature_sweep()
    nsw = agent_count_sweep()
    best = min(range(len(rmse)), key=lambda i: rmse[i])

    print(f"Toy gridworld on synthetic data. Sweep A (averages over {N_AGENTS_A} agents):")
    print("   tau    coverage  adv_rmse  target_off_support")
    for t, c, r, o in zip(TAUS, cov, rmse, off):
        print(f"  {t:6.3f}  {c:8.3f}  {r:8.3f}  {o:8.3f}")
    print(f"Sweep B at tau = {FIXED_TAU} (averages over {REPEATS} draws):")
    print("   N  cov_own  cov_union  off_own  off_union")
    for i, n in enumerate(N_GRID):
        print(f"  {n:2d}  {nsw['cov_task'][i]:7.3f}  {nsw['cov_union'][i]:9.3f}"
              f"  {nsw['off_task'][i]:7.3f}  {nsw['off_union'][i]:9.3f}")
    print(f"Lowest advantage RMSE at tau = {TAUS[best]:.3f}")

    results = {
        "cov_tau_min": round(cov[0], 4),
        "cov_tau_max": round(cov[-1], 4),
        "rmse_tau_min": round(rmse[0], 4),
        "rmse_tau_max": round(rmse[-1], 4),
        "tau_best_rmse": round(TAUS[best], 4),
        "off_tau_min": round(off[0], 4),
        "off_tau_max": round(off[-1], 4),
        "fixed_tau": FIXED_TAU,
        "cov_own_N32": round(nsw["cov_task"][-1], 4),
        "cov_union_N32": round(nsw["cov_union"][-1], 4),
        "off_own_N32": round(nsw["off_task"][-1], 4),
        "off_union_N32": round(nsw["off_union"][-1], 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    renderer = make_figure(cov, rmse, off, nsw, os.path.join(OUT_DIR, "figure.png"))
    print(f"Figure drawn with {renderer}.")
    print(f"Wrote {os.path.join('results', 'results.json')} and {os.path.join('results', 'figure.png')}")


if __name__ == "__main__":
    main()
