# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cocolats18-svg/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/bounty.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cocolats18-svg/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cocolats18-svg/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the under-25,000-visit games most likely to pass 100,000 visits within 30 days: an ensemble of logistic models (one pooled, one split by whether a game has more than five nonzero days) scores each eligible game on sustained growth, spike-versus-sustain shape, staying power (favorites share and session length), and the whole platform's drift that week, while the week's drift and median growth decide the no-breakout case (an empty list) and the number of games clearing a probability floor sets the list length, since a short list scores far better on quiet weeks with only a couple of breakouts.

Run it:

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

It reads `/input/<id>.in` (or `$MAKEFUN_INPUT_DIR`) and writes `{"ranked": [...]}` to `/output/<id>.out` (or `$MAKEFUN_OUTPUT_DIR`), standard library only, deterministic: two runs produce byte-identical output.
