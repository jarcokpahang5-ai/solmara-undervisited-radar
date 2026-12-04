# Undervisited Radar — Solmara entry

Ranks the games in a platform snapshot that are likeliest to break out:
eligible games (under 25,000 visits) expected to reach 100,000 total
visits within 30 days of the snapshot.

## How it works

`main.py` (Python 3, standard library only) reads every `*.in` snapshot
in the input directory (`/input`, or `$MAKEFUN_INPUT_DIR`) and writes a
matching `*.out` file (`/output`, or `$MAKEFUN_OUTPUT_DIR`) holding
`{"ranked": [...]}` with at most 10 game ids, surest first.

The model was fitted offline on the 12 public practice snapshots:

1. **Features per game** — recent daily-visit levels, log-linear growth
   slopes (full window and last 7 days), acceleration, fit consistency,
   favorites share and session length (staying power), headroom to
   100k, and each game's percentile standing inside its own snapshot.
2. **Margin score** — a ridge regression predicts log visits gained
   over the next 30 days; a game is ranked by predicted log gain minus
   the log of the visits it still needs to reach 100,000.
3. **Probabilities** — margins are converted with the empirical
   residual distribution of the fit, giving an estimated breakout
   count for the week.
4. **Week kind** — platform drift measured on established games
   (>= 25k visits) exposes dead weeks: drift under 0.93 returns an
   empty list. Otherwise the pick count maximises the expected
   contest score for the estimated breakout count, with floors by
   week kind (quiet >= 3, normal >= 5, viral = 10), because extra
   wrong picks dilute the score.

The program is deterministic, needs no network, and runs in a few
milliseconds per snapshot.

## Files

- `main.py` — the entrypoint.
- `LICENSE` — MIT.
- `.makefun/owner.json` — make.fun claim file.
