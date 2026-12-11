# Coverage Diagnostic for Reward Transfer in a Toy Gridworld

On a synthetic gridworld with soft-optimal agents, the demo measures how temperature and the number of agents change source-data coverage, advantage-recovery error, and how much target-environment time falls on unvisited states.

Inspired by Tran et al., Scalable Multi-Task Inverse Reinforcement Learning (arXiv:2610.00758). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/irl-coverage-transfer-diagnostic-0758/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Per-agent state coverage at lowest temperature (fraction) | 0.2379 |
| Per-agent state coverage at highest temperature (fraction) | 0.5714 |
| Advantage RMSE at lowest temperature | 0.2615 |
| Advantage RMSE at highest temperature | 1.1518 |
| Temperature with lowest advantage RMSE | 0.1125 |
| Off-support target share at lowest temperature (fraction) | 0.3714 |
| Off-support target share at highest temperature (fraction) | 0.0559 |
| Fixed temperature used in Sweep B | 0.1 |
| Per-agent coverage with 32 agents (fraction) | 0.32 |
| Union coverage of all 32 agents (fraction) | 1.0 |
| Own off-support share with 32 agents (fraction) | 0.369 |
| Union off-support share with 32 agents (fraction) | 0.0 |

- In Sweep A, average per-agent state coverage rose from 0.238 at tau 0.020 to a peak of 0.623 at tau 1.125, then dipped to 0.571 at tau 2.000.
- The share of each agent's target-environment occupancy that fell on states it never visited dropped from 0.371 at the lowest temperature to 0.056 at the highest, though not smoothly (0.292 at tau 0.063, then 0.319 at tau 0.112).
- Advantage RMSE was lowest at tau 0.112 (0.241) and grew to 1.152 at tau 2.000, so in this toy, wider coverage at high temperature came with noisier advantage estimates.
- In Sweep B at tau 0.1, per-agent coverage stayed between 0.179 and 0.355 as the number of agents grew, while union coverage reached 1.000 with 32 agents.
- With 32 agents, the union off-support share was 0.000, but each agent's own off-support share was still 0.369.

## Limits

- This is a toy 7 x 7 gridworld on synthetic data the code generates. Sweep A uses one fixed set of 32 agents and Sweep B averages only 4 draws, so the numbers are noisy.
- It only measures coverage. It fits no IRL method, and full union coverage does not show that other agents' data can identify a given agent's reward without a structural link such as low rank.
- It uses none of the paper's data or code and is not a test of the paper's method or results.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
