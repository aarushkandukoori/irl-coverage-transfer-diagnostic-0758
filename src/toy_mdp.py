"""Toy gridworld helpers for a coverage diagnostic in max-entropy IRL.

This is a toy illustration on synthetic data. Every size, horizon and reward
shape below is a choice of this toy, not taken from any published experiment.

Pure Python standard library (math only), so the demo runs without numpy.
All random draws go through a caller-supplied random.Random, so results are
reproducible for a fixed seed.
"""
import math

SIZE = 7                                   # the toy grid is SIZE x SIZE
N_STATES = SIZE * SIZE
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
N_ACTIONS = len(MOVES)
START = 0                                  # every episode starts top-left
# Three shared goal bumps in the other corners. Agents differ only in how they
# weight these bumps, so the reward matrix has rank at most 3 by construction.
GOALS = [(SIZE - 1, 0), (0, SIZE - 1), (SIZE - 1, SIZE - 1)]
# The target environment adds a wall across row 3 with a gap at the right edge.
WALL = [(3, c) for c in range(SIZE - 1)]


def make_next_state(blocked=()):
    """Deterministic next-state table: nxt[s] is a tuple of N_ACTIONS states.

    Moves off the grid or into a blocked cell leave the agent where it is.
    """
    blocked = set(blocked)
    nxt = []
    for r in range(SIZE):
        for c in range(SIZE):
            s = r * SIZE + c
            row = []
            for dr, dc in MOVES:
                rr, cc = r + dr, c + dc
                ok = 0 <= rr < SIZE and 0 <= cc < SIZE and (rr, cc) not in blocked
                row.append(rr * SIZE + cc if ok else s)
            nxt.append(tuple(row))
    return nxt


def make_rewards(n_tasks, rng, width=1.5):
    """State rewards for n_tasks synthetic agents, a list of n_tasks lists.

    Each agent mixes the same Gaussian goal bumps with its own Dirichlet(0.5)
    weights, so rewards lie in [0, 1] and have rank at most len(GOALS).
    """
    basis = [[math.exp(-((s // SIZE - gr) ** 2 + (s % SIZE - gc) ** 2) / (2 * width ** 2))
              for s in range(N_STATES)] for gr, gc in GOALS]
    rewards = []
    for _ in range(n_tasks):
        g = [rng.gammavariate(0.5, 1.0) for _ in GOALS]
        total = sum(g)
        w = [x / total for x in g]
        rewards.append([sum(w[k] * basis[k][s] for k in range(len(GOALS)))
                        for s in range(N_STATES)])
    return rewards


def soft_log_policy(reward, nxt, tau, gamma=0.9, iters=200):
    """Soft (max-entropy) value iteration for one agent.

    Q(s, a) = r(s) + gamma * V(next(s, a)) and V = tau * logsumexp(Q / tau).
    Updates are done in place (Gauss-Seidel), which converges to the same
    fixed point. After 200 sweeps the value error is below about 3e-8 here.
    Returns log pi as a list of N_STATES lists of N_ACTIONS floats.
    """
    exp, log = math.exp, math.log
    k = gamma / tau
    V = [0.0] * len(reward)
    table = list(zip(range(len(reward)), reward, nxt))
    for _ in range(iters):
        for s, r, (a, b, c, d) in table:
            va, vb, vc, vd = V[a], V[b], V[c], V[d]
            m = va
            if vb > m:
                m = vb
            if vc > m:
                m = vc
            if vd > m:
                m = vd
            V[s] = r + gamma * m + tau * log(exp(k * (va - m)) + exp(k * (vb - m))
                                             + exp(k * (vc - m)) + exp(k * (vd - m)))
    log_pi = []
    for row in nxt:
        z = [k * V[t] for t in row]          # Q / tau up to the shared r(s) / tau
        m = max(z)
        lse = m + log(sum(exp(x - m) for x in z))
        log_pi.append([x - lse for x in z])
    return log_pi


def sample_counts(log_pi, nxt, n_traj, horizon, rng):
    """Roll out n_traj episodes of one agent from START.

    Returns state-action visit counts as a list of N_STATES lists.
    """
    cum = []
    for row in log_pi:
        acc, c = 0.0, []
        for lp in row:
            acc += math.exp(lp)
            c.append(acc)
        cum.append(c)
    counts = [[0] * N_ACTIONS for _ in range(N_STATES)]
    for _ in range(n_traj):
        s = START
        for _ in range(horizon):
            u = rng.random()
            cs = cum[s]
            a = 0
            while a < N_ACTIONS - 1 and u > cs[a]:
                a += 1
            counts[s][a] += 1
            s = nxt[s][a]
    return counts


def occupancy(log_pi, nxt, horizon):
    """Exact expected share of time in each state over `horizon` steps from START."""
    pi = [[math.exp(x) for x in row] for row in log_pi]
    d = [0.0] * N_STATES
    d[START] = 1.0
    occ = [0.0] * N_STATES
    for _ in range(horizon):
        for s in range(N_STATES):
            occ[s] += d[s]
        nd = [0.0] * N_STATES
        for s, p in enumerate(d):
            if p:
                ps = pi[s]
                for a, t in enumerate(nxt[s]):
                    nd[t] += p * ps[a]
        d = nd
    return [o / horizon for o in occ]


def advantage_rmse(counts, log_pi_true, tau, alpha=0.5):
    """RMSE of centred action advantages tau * log pi on visited states only.

    The estimate uses add-alpha smoothed action frequencies. Both estimate and
    truth are centred per state, since only differences across actions matter.
    Units are reward units, so errors are comparable across temperatures.
    """
    sq, n = 0.0, 0
    for row, lp in zip(counts, log_pi_true):
        tot = sum(row)
        if tot == 0:
            continue
        est = [tau * math.log((c + alpha) / (tot + alpha * N_ACTIONS)) for c in row]
        tru = [tau * x for x in lp]
        me = sum(est) / N_ACTIONS
        mt = sum(tru) / N_ACTIONS
        for e, t in zip(est, tru):
            sq += ((e - me) - (t - mt)) ** 2
            n += 1
    return math.sqrt(sq / n)
