# College football power rankings

A self-updating FBS power rating: a blend of an **SRS / Massey** least-squares rating and an
**Elo** rating, rebuilt from game results every Sunday and Monday morning during the season by
GitHub Actions, and published as a static page with GitHub Pages.

- Rankings: `docs/index.html`, served at https://martingriff0.github.io/cfb-power-rankings/ once Pages is on
- Backtest report: `docs/backtest.html` (experiment log, error by week, predicted vs. actual, run comparison)

## How it works

| Piece | What it does |
|---|---|
| Data | [CollegeFootballData.com](https://collegefootballdata.com) API v2. Every game with at least one FBS team. Non-FBS opponents share one "FCS" pseudo-team rating and are never ranked. |
| Cache | Raw API records in `data/raw/<kind>/<year>/<seasonType>_wNN.json`. A season is fetched with **one** call. After that, only weeks with a game that has kicked off and isn't final are fetched again. Every call is counted and logged to `data/api_calls.csv`. |
| SRS | Least squares on margins capped at `srs.mov_cap`, with a home-field term (fitted, or fixed). A light prior (last season's rating, regressed) keeps week-1 ratings sane. |
| Offense / defense | A second least-squares fit, of game totals (not capped), runs beside the SRS margin fit. Offense + defense = the SRS rating, so margins and rankings are unaffected; the same fit gives a pregame predicted total for every game. See Roadmap item 2. |
| Elo | 538-style margin-of-victory multiplier, home-field advantage, regression to the mean between seasons. |
| Blend | Final rating = weighted average of the two, in points vs. an average FBS team on a neutral field. |
| Preseason | Between seasons each team regresses toward a level set by last season's 247Sports talent composite (its standing among FBS teams), not toward average. On since 2026-12-08; see Roadmap item 1. |
| Walk-forward | Seasons from `seasons.first` (2019) onward are replayed week by week. Each game is predicted only from games in earlier weeks (postseason: earlier days). `tests/test_no_leak.py` proves it, and `tests/test_data.py` checks that in every cached season before 2025, earlier weeks also kicked off earlier. |

## Setup

Python 3.11+.

```powershell
git clone https://github.com/martinGriff0/cfb-power-rankings.git
cd cfb-power-rankings
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Put your key in `.env` (`CFBD_API_KEY=...`). `.env` is gitignored, so never commit the key.
Commands that only need cached data run without a key.

## Running locally

```powershell
python -m cfb update                   # fetch what's new, rank, write output/ and docs/index.html
python -m cfb update --backfill        # write a rankings file for every week of the season
python -m cfb update --season 2025 --week 10
python -m cfb fetch --season 2026 --lines --dry-run   # preview game and line fetches
python -m cfb fetch --season 2023 --advanced --dry-run   # roadmap item 4 research data (explicit only)
python -m pytest                       # unit tests
```

Outputs: `output/rankings_<year>_week<N>.json` (one per week; the postseason is week
last-regular-week+1, labeled "Postseason") and `output/latest.json`.

**API budget.** The free tier allows 1,000 calls per month. A full backfill of 2019–2026 took 11 calls.
The weekly `update` also caches the ranked season's betting lines for later backtests, including
Bovada's spreads and totals. A lines failure is only a warning, and the rankings still publish.
A season's first lines fetch is one request. After that, an in-season update re-fetches only weeks
with games in progress or just finished. That's usually the latest week's games and lines, plus
the calendar about once a week: a few calls per run. `data.max_calls_per_run` (40) caps the
requests per command.

**Item 4 research data** (`fetch --advanced`, per-game advanced stats) is never fetched by `update`.
It's one call per season, saved once and never re-fetched. Each file is checked against the cached
schedule. `fetch --gap-check` refetches the week of a game missing from a saved file, one call per
week. It's used only with the owner's OK, as pre-registered in item 4.

## Tuning the model (`config.yaml`)

Every tunable lives in `config.yaml`, with a comment on each:

- `model.blend.srs` / `model.blend.elo`: blend weights (normalized to sum to 1)
- `srs.mov_cap`, `srs.hfa`, `srs.fit_hfa`, `srs.prior_games`, `srs.season_regression`
- `srs.total_prior_games`, `srs.total_season_regression`, `srs.points_prior_games`, `srs.points_per_team`:
  the totals fit behind offense/defense (roadmap item 2). They never change a margin.
- `elo.k`, `elo.hfa`, `elo.mov_cap`, `elo.season_regression`, `elo.elo_per_point`
- `preseason.talent_weight` (15), `preseason.talent_lag` (1 = previous season's composite),
  `preseason.returning_weight` (0), `preseason.require_pre_kickoff_snapshot`: roster-based preseason priors (roadmap item 1)
- `lines.providers` (Bovada first; 2021+), `lines.extra_providers` (fixed: TeamRankings closing spreads for the pre-2021 extra data),
  `backtest.oldest_season` (2021), `backtest.tune_seasons`, `backtest.holdout_seasons`,
  `backtest.extra_seasons` / `extra_warmup_from` / `never_grade` (pre-2021 extra data; 2020 never),
  `report.*` (metric definitions)

Try a value without editing the file with `--set key=value`, which is repeatable. Unknown keys are
rejected, so a typo can't silently do nothing. Every value is type-checked: numbers must be finite
numbers, so a quoted `"nan"` or `"0.5"` is refused. A config can't start its replay
(`seasons.first`) after a season it grades. Sweep ranges need finite bounds and at most 200 values.

## Backtesting and experiments

```powershell
python -m cfb backtest --note "HFA 2.5 -> 3.0" --set srs.hfa=3.0
python -m cfb backtest --sweep elo.k=20,25,30,35 --note "K sweep"    # or elo.k=15:35:5
python -m cfb runs                        # list runs
python -m cfb compare r001 r031           # config diffs, metric changes, flipped games
python -m cfb report                      # rebuild docs/backtest.html
python -m cfb backtest --holdout --note "final check"   # rarely! see below
python -m cfb backtest --extra --note "robustness"       # also grade pre-2021 extra data (never a decision)
```

Every run gets an id (`r001`, ...) and appends one row to `experiments/log.csv`: timestamp, git
commit (with `-dirty` if code or config had uncommitted changes), your note, the full config, and
all metrics. Its per-game file is in `experiments/runs/<id>/games.csv`, with one row per game:

| Column | Meaning |
|---|---|
| `model_margin`, `srs_margin`, `elo_margin` | Predicted home margin (home minus away) |
| `line_margin`, `line_provider`, `line_kind` | The betting line's predicted home margin (`-spread`). Provider: Bovada first for 2021+, teamrankings for the pre-2021 extra data. A game without a spread from those providers has no line; none is borrowed or estimated. Kind is closing or opening. |
| `actual_margin`, `model_error`, `line_error` | Result, and each prediction's error (prediction minus actual) |
| `model_pick`, `model_su`, `line_su` | Straight-up pick and whether it was right (1/0), for the model and for the line's favorite |
| `edge`, `ats_pick`, `ats_result` | Model minus line, the side the model takes against the spread, and W/L/P |
| `model_total`, `actual_total` | Pregame predicted total points (SRS totals fit, from earlier games only) and the actual total. Runs before r057 don't have them. |
| `line_total`, `total_line_provider`, `total_line_kind` | The betting total (over/under): Bovada's closing total only (code-checked). A game without one has no total line; no opening total or other book stands in. Runs before r059 don't have it. |
| `total_error`, `line_total_error`, `total_edge`, `ou_pick`, `ou_result` | Each total's error (prediction minus actual), model total minus line total, the side the model takes (over/under), and W/L/P |

**Metrics** (overall and by season, weeks 1–6 vs. 7+ vs. postseason, conference vs. non-conference,
and line size): model MAE vs. the line's MAE on the same games, straight-up %, and ATS W-L-push
overall and when the model disagrees with the line by 3+, 7+ and 10+ points. The line's own
numbers appear as a baseline row in every report. Totals (from r059) are graded the same way
against the closing over/under, each season listed before the pooled result.

**Avoid fooling yourself.**
- Decisions use only 2021 and later (`backtest.oldest_season`), the first season of the one-time
  transfer exception. Older seasons are extra data only (`--extra`): a separate column, never a
  decision. 2020 is never graded. See the Roadmap ground rule. These rules are constants in the
  code, so no `--set`, sweep or `--config` file can bend them. A config is refused if it grades 2020,
  lowers `oldest_season` below 2021, grades a 2021-or-later season as extra data, takes 2025 out
  of the holdout, or puts one season in two columns. Sweeps of `backtest.*` settings are refused too.
- Tune on 2023–2024 (`backtest.tune_seasons`). 2025 is the holdout, evaluated only with
  `--holdout`, reported in its own column, and counted. After 3 looks you get a loud warning.
- **Holdout record.** Two formal looks, both at spreads: runs r051 and r052 (one decision, the
  preseason prior). Separately, on 2026-12-08 the guide saw 2025's season-average points per team
  while choosing the totals defaults. That was a descriptive number, not a model evaluation, and no
  setting depends on it. Any 2025 totals check (roadmap item 3) must report this exposure. The
  grading code itself refuses 2025 unless it's passed as the holdout, so even a direct caller can't
  grade it by accident.
- Small differences are noise. ATS% has a standard error of about ±1.3 points at ~1,500 picks.
  `compare` prints the paired MAE change with a team-clustered 95% interval and says "likely real"
  or "within noise". It says "inconclusive" when the clustered variance is zero or too close to
  zero to trust. That's a deliberately conservative cutoff, below 1e-9 of the summed squared
  changes, and it can also hide a real but tiny standard error. The report page computes the same
  thing.
- **Like with like.** `compare` and the report show changes between two runs only when both graded
  the same games with the same recorded final scores. Spread (ATS) changes, flipped ATS picks and an
  "unchanged" baseline also need the same lines: the same quote, provider and kind. Otherwise each
  run's own numbers and game count stand side by side. Runs over the configured tuning seasons
  are the "tuning set"; runs over other seasons are labeled context. The report opens on the latest
  tuning-set run.
- A run keeps the config it ran with. Where a setting didn't exist yet, `compare` and the report
  page show the value the run effectively used, marked *implied*. For example, r033–r048 used
  same-season talent with no kickoff cutoff (`talent_lag` 0, `require_pre_kickoff_snapshot` false),
  and r053–r054 graded the extra data against `lines.providers`.

### v1 results (tuning seasons 2023–2024, 1,590 FBS-vs-FBS games, Bovada closing lines)

| | MAE | Straight-up | ATS |
|---|---|---|---|
| Model (run r031) | 13.11 | 70.8% | 49.4% (767-786-35) |
| Betting line (baseline) | **12.08** | **72.3%** | – |

The line is about 1 point of MAE better. That's expected for a results-only model: the line also
knows injuries, quarterback changes and roster turnover. The biggest gaps are in weeks 1–6 and in
non-conference games, so better preseason priors are the obvious next step. Runs r002–r030 are the
sweeps that set the v1 defaults.

**Since 2026-12-08 the live model also uses the preseason talent prior** (roadmap item 1). On
2021–2024 it has MAE 12.82 against v1's 13.16 and the line's 12.19. On the 2025 holdout, looked at
once, it has 12.43 against v1's 12.75 and the line's 11.82.

## Automation (GitHub Actions + Pages)

`.github/workflows/update-rankings.yml` runs at 13:17 UTC (9:17 AM EDT / 8:17 AM EST) on Sundays and
Mondays, August through January, and on demand (Actions tab, then Update rankings, then Run workflow,
with optional season and backfill inputs). It installs dependencies, runs the tests, runs
`python -m cfb update`, and commits changed `data/`, `output/` and `docs/` as `github-actions[bot]`.
Each August, before the first kickoff, `update` also fetches the new season's schedule and saves a
dated snapshot of that season's talent and returning-production numbers in `data/raw/snapshots/`.
Two kinds of roster file, kept apart:
- **The pre-kickoff snapshot** is the only source of same-season inputs while the kickoff cutoff
  (`require_pre_kickoff_snapshot`) is on: returning production, or talent with `talent_lag: 0`.
  No regular file is fetched or used for them. Today that's research. If a same-season weight is
  ever switched on, it's the live path too, which needs `capture_snapshots: true`; `update` warns
  when it's off. It retries, one call per run, until it covers 90% of FBS teams or the season kicks
  off. The coverage notes record a season without one. A replay with the cutoff off (an explicit
  historical replay) still uses regular files.
- **The regular file** is next season's lagged talent. It's never fetched before its own season's
  opener. The next season's first `update` (in August) fetches it, and while it covers less than 90%
  of the season's FBS teams it's retried, one call per run, until the next season may have started.
  From 2027 on, it counts only if it was saved before that season's opener, so the cutoff is
  checked twice: when a request is sent and when its response arrives. A missing or empty file
  isn't fetched after the cutoff, a late response isn't saved, and a retry is kept only if it
  covers more. Without a cached schedule, a season "may have started" from August 1 of its year.

- **Tests on every push:** `.github/workflows/tests.yml` runs `python -m pytest -q` on Ubuntu with
  Python 3.12 for each pushed commit, read-only and without the CFBD secret. A failure that shows only
  on Linux is then caught when the change is made. The scheduled update still runs the tests itself
  before it publishes. Its bot's pushes don't trigger this workflow.
- **Secret:** the repository secret `CFBD_API_KEY` (Settings → Secrets and variables → Actions).
- **Pages:** Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`.
  GitHub doesn't rebuild Pages for pushes made with the workflow's own token, so after the bot pushes,
  the workflow requests a Pages build itself. A manual run can force one with `rebuild_pages`.
- GitHub turns off scheduled workflows after 60 days with no repository activity. If the Actions tab
  says the workflow is disabled when August comes around, click **Enable workflow**.
- GitHub can start a scheduled run late, and under heavy load it may skip one. The top of the hour is
  busiest, hence minute 17. In December 2026 two runs scheduled for 13:00 started 15 and 21½ hours
  late. If an update hasn't appeared, start one by hand: **Run workflow** runs the current `main`.
- If you run `update` locally too, `git pull` first: CI commits to the same files.

## Layout

```
cfb/                 package: api, cache, data, models/{srs,elo}, engine, rankings,
                     backtest, metrics, experiments, report, site, templates/
config.yaml          every tunable
data/raw/            cached API responses (committed); snapshots/ = pre-kickoff research copies
output/              rankings JSON
experiments/         log.csv + runs/<id>/
docs/                index.html (rankings), backtest.html (report), served by Pages
tests/               SRS and Elo known answers, no-leak, fetch planning, grading, rankings,
                     offense/defense acceptance (outputs pinned from the code before item 2)
```

## Roadmap

v1 ships as is, and none of these require changing its design.

**Ground rule for all testing** (revised 2026-12-08):
- **Decisions use only 2021 and later.** Every tuning choice and every pass/fail rule uses only the
  tuning seasons and the holdout. 2021 was the first season of the NCAA's one-time transfer exception,
  so earlier seasons were played under different roster rules. `backtest.oldest_season` enforces this.
- **Older seasons are extra data.** They're an opt-in robustness check: `--extra` grades
  `backtest.extra_seasons` (now 2017–2019, warmed up from 2016) in a separate column, which never
  feeds a decision. Its lines are TeamRankings closing spreads (CFBD has no Bovada for 2017–18), and
  the config check requires exactly that. A game without a TeamRankings closing spread gets no line:
  nothing is borrowed from another book, taken from an opening line, or estimated.
- **2020 is never graded** (`backtest.never_grade`): 19 cross-tier games and half schedules make it
  unreliable. No `--set`, sweep or `--config` file can bring it back, and the same goes for the
  2021 floor and the sealed 2025 holdout.
- **Watch the drift.** If 2022+ keeps pulling away from 2021, 2021 may need the same "older era" flag.

**The evidence:** Power vs. Group of 5 head-to-head games, from the repo cache.
- **Games:** completed FBS-vs-FBS games between a Power team and a G5 team.
- **Power:** SEC, Big Ten, Big 12, ACC, Pac-12 and Notre Dame. The Pac-12 counts as G5 from 2024.
- **Adjusted margin:** Power points minus G5 points, with 2.5 points of home field taken out. The ±
  is one standard error.

| Season | Games | Power win % | Adjusted margin |
|---|---:|---:|---:|
| 2016 | 108 | 78.7% | +15.1 ± 1.9 |
| 2017 | 112 | 83.0% | +18.2 ± 1.9 |
| 2018 | 112 | 81.2% | +16.6 ± 1.8 |
| 2019 | 115 | 75.7% | +16.8 ± 2.0 |
| 2020 | 19 | 68.4% | +6.4 ± 5.3 (COVID: half schedules) |
| 2021 | 106 | 74.5% | +15.0 ± 1.9 |
| 2022 | 106 | 83.0% | +17.2 ± 1.9 |
| 2023 | 110 | 85.5% | +18.2 ± 1.9 |
| 2024 | 112 | 83.9% | +20.0 ± 1.9 |
| 2025 | 112 | 84.8% | +19.8 ± 1.8 |

2016–19 average about +16.7 and 2023–25 about +19.3. That gap of about 2.6 points is about 1.8
standard errors: suggestive, not proven. Most of the gap also comes from the last two rows:
- **Without 2025:** 2016–19 against 2021–24 is only +0.95 points.
- **2024 depends on classification:** it drops from +20.0 to +18.1 if the two remaining Pac-12 teams
  count as Power.
- **2025 is the holdout season,** so its row must not be used to choose a future cutoff.

For now, 2021 stays in the decision set. Caveats: head-to-head margins depend on which G5 teams get
scheduled, and the 2.5-point home adjustment is a fixed assumption. 2020 is never graded, but it is
still replayed, so it carries the ratings into 2021.

In order:

1. **Preseason priors from roster data.** Today a team starts each season at last season's rating
   pulled toward average, so the model knows nothing about who left or arrived. It trails the line
   most in weeks 1–6 (+1.65 MAE, against +0.53 from week 7 on). Blend that prior with two roster
   measures:
   - **team talent** (`/talent`): every rostered player's recruiting rating, incoming transfers
     included;
   - **returning production** (`/player/returning`): the share of last season's production that's
     back.

   Guidelines:
   - Measure the roster the market produced, not the market itself. Use each team's standing among
     that season's FBS teams (rank or percentile), not raw portal rankings or transfer counts, whose
     meaning drifts as the market changes (NIL in 2021; revenue sharing and 105-man rosters in 2025).
   - Keep it to one to three weights, tuned on 2021-or-later seasons. Keep them only if they help in
     each tuning season separately, not just on average. The 2025 holdout, the first season of
     revenue sharing, then tests whether they survive a market shift.
   - Use only what was known before kickoff. Portal entries carry a transfer date; check when talent
     numbers are published.
   - It costs one call per season per source, about 12 calls for 2021–2026.

   The line already prices this in, so the goal is closing the early-season gap, not beating the line.

   **Status: built, and switched on 2026-12-08** after the checks below (`preseason.*` in
   `config.yaml`; with both weights at 0 it reproduces v1 exactly). Tuned on 2021–2024 (runs
   r032–r048):

   | Tuning seasons 2021–24 | Priors off (r032) | Talent weight 15 (r039) |
   |---|---|---|
   | MAE, all games | 13.16 | 12.81 (−0.35; 95% interval −0.51 to −0.20, team-clustered) |
   | MAE by season, 2021 / 22 / 23 / 24 | 13.41 / 13.01 / 13.12 / 13.10 | 13.11 / 12.51 / 12.80 / 12.81 |
   | MAE, weeks 1–6 | 13.61 | 12.82 |
   | ATS | 49.2% | 48.4% (within noise) |

   Returning production (`usage` or `percentPPA`) gained at most 0.005 overall and made at least one
   season worse every time, so its weight stays at 0.

   **Astra review (2026-12-08): accepted as is, with follow-ups.** The cached 2025 talent numbers
   differ from 247's Aug 26 release (Georgia and Alabama were revised; the first game was Aug 23),
   and week 1 carries half the gain. So the holdout check waits until the talent inputs are shown to
   be known before kickoff. Next: test lagged talent, fix the issues found, and fix the holdout pass
   rule before spending any looks.

   **Pre-registered lagged-talent test** (written 2026-12-08, before it was run):
   - **Arms:** v1 (both weights 0) against `talent_weight` 15 with `talent_lag` 1. Season Y uses
     season Y−1's composite; the 2020 composite serves only as the input to 2021. `returning_weight`
     stays 0 and everything else stays at its default.
   - **Data:** tuning seasons 2021–2024, the same FBS-vs-FBS games in both arms. The 2025 holdout
     stays sealed.
   - **Reported:** the paired MAE change (lagged arm minus v1) overall with a team-clustered 95%
     interval, in each season, and in weeks 1–6.
   - **"Most of the gain survives"** means all three hold: the overall change is at most −0.176
     (half the same-season −0.352); the 95% interval is entirely below zero; MAE improves in each of
     the four seasons.
   - **If it passes:** prior-year talent carries real predictive value. It describes the previous
     season's roster, so it can't contain information about the season being predicted. Before the
     holdout look there must also be evidence that the cached numbers match what was published
     before kickoff.
   - **If it improves every season, with the interval below zero, but keeps less than half:** it's
     a weaker candidate. I report it and we decide together before any holdout look.
   - **Otherwise:** stop. The weights stay at 0, and from 2027 a talent snapshot is saved before each
     season's first kickoff, so same-season talent can be tested honestly.

   **Result of the lagged test** (runs r049 vs r050, after the pre-registration above): passes all
   three criteria.
   - **Overall:** −0.342, which is 97% of the same-season gain; 95% interval −0.500 to −0.183.
   - **Every season better:** 2021 −0.34, 2022 −0.46, 2023 −0.31, 2024 −0.25.
   - **Weeks 1–6:** 13.61 → 12.83.
   - **Lagged vs. same-season talent** (an extra comparison, outside the decision rule): lagged was
     0.010 worse, with an interval of −0.016 to +0.035, so within noise. Comparing two inputs this
     way doesn't say how much of either gain came from later revisions.
   - **Wording correction** (second Astra review): the pre-registration's "can't contain information
     about the season being predicted" is too strong. Last season's composite describes last season's
     roster, which makes such information very unlikely, not impossible.

   **Input evidence for the holdout.** The 2025 arm uses the 2024 composite. Dated August 2024 tables
   match the cached values:
   - all ten top-ten scores, Alabama 1,018.28 through Notre Dame 905.52 ([Clemson Insider, Aug 23,
     2024](https://www.theclemsoninsider.com/2024/08/23/where-clemson-ranks-nationally-in-talent-level/),
     checked by the guide);
   - every SEC and Big Ten team's score and national rank, down to No. 63 Illinois
     ([Louisiana Sports, Aug 22](https://www.louisianasports.net/2024/08/22/247sports-reveals-team-talent-composite/latest-stories/);
     [UW Dawg Pound, Aug 23](https://www.uwdawgpound.com/2024/8/23/24226223/bigten-talent-comparison);
     checked by Astra).

   That's 36 of the 131 teams the holdout used (the top ten plus every SEC and Big Ten team, after
   overlap): strong but partial evidence, since the full ordering wasn't verified. The holdout's numerical pass and the provenance of its inputs are
   separate questions.

   **2025 holdout check** (runs r051 vs r052: one decision, using 2 of the 3 counted looks):
   **passed, so the prior was switched on (`preseason.talent_weight` 15, `talent_lag` 1).**
   - **Overall:** 2025 MAE 12.75 → 12.43; paired change −0.314, 95% interval −0.558 to −0.069.
   - **Weeks 1–6:** 12.99 → 12.06. Weeks 7+ flat.
   - **ATS:** 49.6% → 50.6%, within noise.
   - **Watch:** predictions are now slightly too spread out (calibration slope 0.92 on 2021–24,
     where 1.0 is calibrated). Worth a look in a future tuning round on 2021–24 only.

   **Extra data, pre-2021** (runs r055 vs r056; a robustness check, never a decision): on 2017–2019
   (2,322 games) the prior also cut MAE from 13.38 to 13.04, the same −0.34 as on 2021–2024
   (paired change −0.341, 95% interval −0.516 to −0.167). That's consistent with a gain that isn't
   specific to the transfer-portal era, though matching point estimates don't prove it. By season
   the changes were −0.38 (2017), −0.23 (2018) and −0.41 (2019), and 2018's own interval crosses
   zero.
   - **Lines:** one provider throughout, TeamRankings closing spreads (code-checked). They cover 2,293 of the 2,322
     games. The other 29 have no teamrankings spread, so they have no line and drop out of every
     line-based number. Nothing is filled in. Closing-spread coverage in CFBD's 2017–19 data by
     provider: numberfire 2,294, teamrankings 2,293, consensus 2,238, Caesars 1,460, Bovada 318.
   - **Against the line** (same 2,293 games): the line's MAE is 12.32. The prior narrows the
     model's gap to it from 1.06 to 0.72 points (0.63 on 2021–2024). ATS went from 48.6% to 49.5%.
     That's descriptive only: each figure carries about ±2 points at 95% (about 2,250 graded
     picks), and the paired uncertainty of the change wasn't computed.
   - Runs r053–r054 graded the same games against Bovada first. Bovada covered only 318 games and
     the other 2,004 had no line, so their line comparison was too thin to use. Their model numbers
     match r055–r056, because the line doesn't affect predictions.

   **Holdout pass rule** (fixed before any look): one run of the two frozen arms on 2025
   FBS-vs-FBS games. Turn the prior on only if the upper end of the 95% interval for the paired MAE
   change (mean ± 1.96 × team-clustered standard error) is below zero. Anything else is
   inconclusive or a fail: the default stays 0, and 2025 results are never used to choose settings.
2. **Offense/defense ratings.** Fit two equations per game: margin and total, which is the same as
   fitting each team's points. The margin half is today's SRS (overall rating = offense + defense),
   so with equal prior weights on offense and defense the overall rating and ranking don't change.
   The total half gives offense and defense ratings and a predicted total for every game.
   Caveat: points-based "defense" is opponent-adjusted points allowed, so it also absorbs pick-sixes,
   return touchdowns and pace.

   **Status: done (2026-12-08), from cached scores, no API calls.**
   - **How:** before every slate, from earlier games only, a second least-squares fit of the actual
     game totals runs beside the margin fit: total = 2 × points per team + each team's total effect.
     Offense = (SRS rating + effect) / 2 and defense = (SRS rating − effect) / 2. The margin fit is
     the same code as before, and nothing from the totals fit flows back into it.
   - **Capped blowouts:** the margin half sees at most 28 points; the total half sees every point.
     So in a blowout the capped points count half toward each side: a 70–0 win counts as 49–21 for
     offense and defense. The game still contributes all 70 observed points to the totals fit used
     for later predictions.
   - **Scoring level:** each season fits its own points per team, pulled toward the previous
     season's final level by 20 pseudo-games until its own games take over. Team effects, offense
     and defense are relative to that season's average.
   - **The 2023 clock rules**, which cut scoring (checked on 2021–24 only):
     - The level carried in from 2022 (27.1 points per team) refit to 26.4 after two weeks (2023
       actual: 26.7).
     - The signed error was normal: 2023 weeks 1–2 ran +1.0 high, within the +0.5 to +2.7 of the
       other seasons.
     - Accuracy wasn't normal. 2023's first six weeks were the least accurate of the four seasons,
       and from week 7 on it was the most accurate. That fits the rule change but doesn't prove it.
       Judge totals season by season (item 3).

     | Predicted-total MAE | 2021 | 2022 | 2023 | 2024 |
     |---|---|---|---|---|
     | Weeks 1–2 | 13.43 | 12.68 | 15.63 | 13.32 |
     | Weeks 3–6 | 13.88 | 12.51 | 14.72 | 13.60 |
     | Weeks 7+ | 13.51 | 13.92 | 12.82 | 13.77 |

     These are from r058, with the level-prior fix below. r057's figures differ by at most 0.05,
     with the same pattern.
   - **Acceptance** (every margin, spread and ranking unchanged under the live config, including
     past the cap):
     - Outputs pinned from the code before this change, on a test league with a 70–0 and a 3–66
       blowout, match exactly: the SRS margin, Elo margin and blended prediction of all 70 games and
       all 10 weekly rankings, under the live config and two other totals settings.
     - Run r057 (live config, 2021–2024 plus extra data) matches r056 in all 27 columns of all
       5,458 games, 990 of them past the cap. That's exact at the stored precision (two decimals);
       the test-league check above is exact unrounded.
     - The 14 weekly files of the 2026 rankings and `latest.json` (week 14's copy), rebuilt with the
       new code, match in every field except the generation timestamp. Only the offense/defense
       fields were added.
   - **Level-prior fix** (Astra review, `b2bcc9e`): the 20 pseudo-games now act on the published
     scoring level, and each season's team-effect priors are centered on its FBS teams. Margins
     can't move, and the checks confirm it:
     - r058 matches r056 in all 27 columns of all 5,458 games;
     - every 2026 pregame SRS margin, Elo margin and blended spread (901 games, unrounded) is
       unchanged;
     - the rebuilt 2026 files match in every legacy field (31,215; all but the generation
       timestamps).

     What moved, by week:
     - **Offense and defense:** at most 0.03 points (week 1), and 0.0005 or less from week 5 on.
     - **Their ranks:** only in weeks 1–3, by at most two places.
     - **Points per team:** week 1 went 25.80 → 25.86, week 2 25.81 → 25.84, and from week 3 on it
       differs by 0.01 or less.
     - **Predicted totals for 2021–24:** at most 1.29 points. Season MAE moved by under 0.01. Only
       2021 shows it at two decimals (13.69 → 13.68), so the commit message's "unchanged to two
       decimals" was wrong for 2021; 2024 reads 13.70 both times.
   - **Not done here:** grading totals against betting lines is item 3. From r057 on, `games.csv`
     has `model_total` and `actual_total` for it.
3. **Totals backtest.** Grade the model's total against Bovada's closing over/under the same way spreads
   are graded:
   - total MAE vs. the line;
   - over/under record overall and at 3+/7+/10+ points of disagreement;
   - the same breakdowns and tune/holdout split;
   - a totals section in `docs/backtest.html`.

   The cache already has Bovada closing totals and final scores for every 2023–24 FBS-vs-FBS game
   (792 + 798), so this needs no new API calls. The 2025 totals come with the holdout lines fetch.
   `log.csv` is rewritten with the union of columns, so existing runs stay intact. A scores-only model
   should trail the closing total by more than it trails the spread (weather, pace, quarterback news).
   - **Judge totals season by season.** Rules and styles of play change every year (the 2023 clock
     rules cut scoring), so a pooled number can hide a season the model gets wrong. Report each
     season on its own before any pooled verdict.
   - The totals settings (`srs.total_prior_games`, `srs.total_season_regression`,
     `srs.points_prior_games`) are untuned defaults. Early-season errors swing the most (2024
     weeks 3–6 ran 3.1 points low on average), so that's where tuning would start.

   **Status: done (2026-12-08), from the cache, no API calls. The totals settings were held at their
   item 2 defaults, and 2025 stayed sealed.**
   - **How:** the benchmark is Bovada's closing total only, code-checked. A game without one has no
     total line; no opening total or other book stands in. Every graded game in 2021–24 has one.
     The 2017–19 extra data's totals aren't graded. Each total is graded like a spread:
     - model MAE against the closing total's MAE, on the same games;
     - signed bias (predicted minus actual);
     - the over/under record, overall and at 3+/7+/10+ points of disagreement.

     The model takes the over when it predicts more points than the line.
   - **Results:** r059 covers the 2023–24 tuning set. r060 covers 2021–22, shown only as context
     and not pooled with it.

     | Season | Games | Model total MAE | Closing total MAE | Gap | Spread gap, same run | O/U W-L-P | O/U% | 3+ | 7+ | 10+ |
     |---|---|---|---|---|---|---|---|---|---|---|
     | 2021 (context) | 770 | 13.68 | 12.58 | +1.10 | +0.47 | 370-389-11 | 48.7% | 48.8% | 39.2% | 38.7% |
     | 2022 (context) | 776 | 13.39 | 12.06 | +1.33 | +0.52 | 363-400-13 | 47.6% | 48.9% | 50.9% | 49.1% |
     | 2023 | 792 | 13.65 | 12.79 | +0.87 | +0.70 | 404-379-8 | 51.6% | 50.3% | 45.1% | 48.0% |
     | 2024 | 798 | 13.70 | 12.73 | +0.97 | +0.81 | 379-401-17 | 48.6% | 47.3% | 51.9% | 51.8% |
     | **Pooled 2023–24** | 1,590 | 13.68 | 12.76 | +0.92 | +0.76 | 783-780-25 | 50.1% | 48.9% | 48.3% | 49.7% |
   - **Reading:**
     - The model trails the closing total in every season, by 0.9 to 1.3 points. That's more than
       it trails the spread in the same season (0.5 to 0.8), as expected for a scores-only model.
     - **Over/under:** a coin flip on the tuning set: 783-780-25, 50.1%. Treating the 1,563 decided
       picks as independent gives roughly ±2.5 points at 95%; games that share teams make the real
       margin somewhat wider. No season and no band shows a positive edge.
     - **The one cell that stands out is adverse.** The 2021 7+ band went 65–101–4 (39.2%), with a
       nominal two-sided p of about 0.006. Treat it as exploratory: it's one of many season and
       band cells looked at, and the picks aren't independent.
     - **Bias:** pooled, the model's totals are within half a point of the actual totals (−0.44
       on 2023–24, +0.20 on 2021–22). By season they range more widely: −0.27, +0.66, −0.18 and
       −0.69 for 2021–24. Bovada's closing totals ran 1.33 points low on 2023–24 and 0.41 high on
       2021–22.
     - **Early vs. late, by season:** pooled 2023–24, weeks 1–6 trail by 1.06 against 0.85 from
       week 7 on. That comes from 2023 (+1.29 vs. +0.66); 2024 reverses it (+0.80 vs. +1.03). 2021
       and 2022 are a little worse early (+1.23 vs. +1.07, and +1.43 vs. +1.33).
   - **Not done:** tuning the totals settings. If it's tried, do it on 2023–24 with every season
     reported on its own. Any 2025 totals check must report the 2025 exposure in the holdout
     record.
4. **Play-based offense/defense, then special teams.** Use `/stats/game/advanced` or `/drives`, about one
   call per season each. `/plays` needs one call per week, about 16 per season. Use `/ratings/sp`
   (SP+ splits) only as a benchmark, never as an input. Special teams come last: they're the noisiest
   and smallest component.

   **Phase 1, pre-registered 2026-12-10, before any efficiency data was fetched.** Designed with an
   Astra review. Nothing here changes once the data or results arrive.
   - **Question:** does an opponent-adjusted efficiency rating, built walk-forward like SRS, add
     predictive information to today's spread model? Phase 2 (play-based offense/defense and totals,
     with the SP+ splits as a benchmark) and phase 3 (special teams) stay open either way.
   - **Data:** `/stats/game/advanced` with `seasonType=both` and `excludeGarbageTime=true`.
     - One call per season, 2019–2024: 6 calls, at most 8 attempts in all. Any failure stops the
       fetch. 2019–20 only warm up the model.
     - The fetch is an explicit command, never part of the scheduled update. Each file records its
       request, receipt time, a content hash and its check result.
     - **Checked against the schedule before any run:** two opposing rows per completed FBS-vs-FBS
       game, sides taken from the schedule, and one team's offense matching the other's defense.
     - An unexplained missing pair or conflicting rows stop the work. A confirmed gap at CFBD's end
       skips only that game's efficiency update, and the game still counts everywhere else.
     - Nothing is filled in or estimated.
   - **Efficiency margin:** `x = (p_home − p_away) × L`.
     - `p` is an offense's PPA per eligible play, garbage time excluded.
     - `L` is the mean eligible plays per offense in the season's earlier FBS-vs-FBS games, frozen
       before each slate. Before a season's first slate it's last season's final value, and the
       first slate of 2019 uses 65.
   - **Points conversion:** `c_S = Σ x·clip(y, ±28) / Σ x²`. Here `y` is the score margin, summed
     over checked FBS-vs-FBS games from seasons before S. 2019 uses `c = 1`.
   - **Rating:** today's margin SRS solver, run on `c_S × x`.
     - It has its own prior and fitted home field.
     - Its settings are the score SRS's: the 28-point cap, home field 2.5 with 20 pseudo-games,
       1 prior game, 0.35 regression toward the talent target, and −10 and −25 priors for new and
       FCS teams.
     - Score SRS, Elo, totals and offense/defense are untouched.
   - **One arm, fixed in advance:** an equal three-way blend (`model.blend` srs 0.5, elo 0.5,
     eff 0.5, so each part weighs 1/3), against today's model.
   - **Measure:** the paired change in absolute error over the same completed FBS-vs-FBS games,
     lined or not, with predictions at stored precision and team-clustered 95% intervals.
   - **Pass only if all four hold:**
     1. Pooled 2023–24: the upper end is below 0, and the change is −0.10 or better.
     2. 2023 and 2024: each change is below 0.
     3. 2021 and 2022: each interval's upper end is below +0.15.
     4. Every interval used is usable. Otherwise the result is inconclusive.
   - **Otherwise:** the weight stays 0, and the result is recorded as tried.
     - The code stays behind `eff` 0, with the frozen specification, tests and run IDs.
     - The config, the scheduled requests and the published numbers don't change.
   - **Described, never deciding:**
     - weights 0.2 and 0.5, and the efficiency rating alone;
     - at 1/3, a total-PPA margin, and a success-rate margin, which doesn't use CFBD's
       expected-points model;
     - ATS on Bovada closing spreads with counts, and calibration;
     - weeks 1–6, week 7 on and the postseason;
     - `c_S`, `L`, home field, cap rates and coverage by season.

     None of these can replace the arm. Every season is shown first, then the 2023–24 pool.
   - **Holdout, only if it passes and with the user's OK:** one spread-only run of the frozen arm on
     2025, paired with r052, as the third counted look.
     - Totals aren't graded, stored, printed or published in that run.
     - Before any number that uses results, the run requires an exact match to r052 on the complete
       set of game IDs, each baseline prediction at stored precision, and each recorded final
       margin. Any mismatch ends the look as inconclusive.
     - Switch on only if the upper end of the 2025 interval is below 0.
   - **Limits:** results are retrospective.
     - CFBD values every play with one expected-points model, and says its original date is
       uncertain. The success-rate margin is the check on that.
     - Today's data may differ from what was published at the time.
     - Live timing gets designed only if the rating is switched on.

   **Amendment, 2026-12-10: approved by the owner before the calls it covers, and before any graded
   efficiency result was seen.**
   - **The cap:** the pre-registered cap of 8 requests still applies to everything else. It rises to
     10 solely for three 2024 gap checks, regular-season weeks 4, 12 and 14. Ten is the ceiling,
     failures and retries included.
   - **Why:** the coverage check found four 2024 FBS-vs-FBS games with no rows:
     - Army–Rice and Sam Houston–New Mexico State, week 4;
     - Miami (OH)–Kent State, week 12;
     - Western Michigan–Eastern Michigan, week 14.
   - **Requests used by then: seven.** That's the six season fetches plus 2019's week-4 check, which
     confirmed Texas State–Georgia State as a gap at CFBD's end.
   - **Stop rule:** a week's response that fails its completeness check, or that contains a missing
     game, stops the work, and what happened is reported.

   **Build notes, 2026-12-10, before any graded efficiency run** (after Astra's build review):
   - **The verdict:** `python -m cfb item4` applies the four conditions above to the stored
     two-decimal predictions in exact arithmetic. A change of exactly −0.10 counts as met, and an
     upper end exactly at 0 or +0.15 doesn't.
   - **Which runs it judges:** only today's model against the arm, all four runs at one clean
     commit, each holding exactly its cohort's scheduled games. Anything else stops with no verdict.
   - **Two stops not spelled out above:** a points conversion that isn't a positive number, and a
     season after the first with no earlier pairs to fit one on. Either halts the run for
     investigation. Nothing is flipped or substituted.
   - **The runs:** one command each, with a note naming its role: today's model, the arm, or
     described only.

   **Result of phase 1, development (retrospective), 2026-12-10: PASS.**
   - **The runs:** 14 at `c145282` with a clean tree and no API calls, one command each, with a note
     naming its role. Today's model and the arm are r061/r062 (2023–24) and r068/r069 (2021–22). The
     described runs are r063–r067 and r070–r074. The fresh references match r059 and r060 game for
     game. The verdict came from `python -m cfb item4`.

     | Season | Games | Today's model MAE | With efficiency | Change | 95% interval |
     |---|---|---|---|---|---|
     | 2021 | 770 | 13.070 | 13.081 | +0.011 | −0.124 to +0.146 |
     | 2022 | 776 | 12.544 | 12.442 | −0.102 | −0.254 to +0.051 |
     | 2023 | 792 | 12.807 | 12.699 | −0.108 | −0.222 to +0.005 |
     | 2024 | 798 | 12.854 | 12.689 | −0.165 | −0.363 to +0.033 |
     | **Pooled 2023–24** | **1,590** | **12.831** | **12.694** | **−0.137** | **−0.269 to −0.005** |

   - **The conditions:** all four are met, two narrowly. The pooled upper end is 0.005 below zero,
     and 2021's upper end, +0.146, is just under the +0.15 harm limit. Neither tuning season's own
     interval excludes zero.
   - **Described, never deciding:**
     - **Where the gain comes from (2023–24):** regular-season week 7 on −0.203 (−0.358 to −0.047)
       and the postseason −0.242. Weeks 1–6 gain only −0.028, so it's in-season play data, not the
       preseason prior.
     - **Without CFBD's expected-points model:** the success-rate margin did at least as well, at
       −0.153 in 2023 and −0.272 in 2024. The total-PPA margin went the same way but was weaker
       (−0.094 and −0.124).
     - **The efficiency rating alone** is worse than today's model (+0.295 and +0.096): it
       complements the score-based parts and doesn't replace them. A weight of 0.2 also helped in
       2023 and 2024, by −0.078 and −0.124.
     - **Calibration:** today's model is over-spread (slope 0.88–0.91 in 2022–24), and the arm brings
       it to about 1.0. An exploratory check, outside the pre-registration: shrinking today's model
       walk-forward gains −0.048, and the arm beats that shrunk model by −0.089 (−0.176 to −0.002).
       So roughly a third of the gain is calibration.
     - **Against the closing line:** no gain in ATS (751-803-35 → 745-808-35). The MAE gap to the
       line narrows from 0.76 to 0.62.
     - **The efficiency part itself:**
       - the conversion `c` held at 0.66–0.68 points per unit every season, through the 2023 clock
         rule;
       - plays per offense (garbage time excluded) fell from about 64 to 61;
       - the efficiency home field was +0.5 to +2.0 points.
   - **Status at the time:**
     - The live efficiency weight stays 0.
     - The registered 2025 holdout look (spread-only, third counted look, paired with r052) is built
       and dry-run clean at `9cb97e4`.
     - It was on hold until the owner authorized it. See the holdout check below.
     - Under item 1's rule, a single season passes only if its upper end is below 0. Even if 2025's
       true gain matched 2023–24's, that happens about 30% of the time, so an inconclusive result
       wouldn't mean there's no gain.

   **2025 holdout check (run r075, the third and final counted look), 2026-12-10: PASS, by less than
   a thousandth of a point.** The live efficiency weight stays 0 until a separate rollout decision.
   - **The run:** with the owner's authorization, one fetch of 2025 efficiency data, the
     pre-registered request (`fetch --season 2025 --advanced --holdout-look`).
     - Its check passed: all 808 FBS-vs-FBS games and all 126 games against FCS teams paired, with no
       gaps or conflicts.
     - Then `python -m cfb item4-holdout` ran once at `6d7a029`. The look was logged as r075 before
       any 2025 number was computed.
   - **Parity:** today's model matched r052 exactly on all 808 games: game ids, stored predictions
     and final margins.
   - **Result:** spread-only, the arm against r052's stored predictions, in exact hundredths.

     | 2025 | Today's model (r052) | With efficiency (r075) |
     |---|---|---|
     | MAE, 808 games | 12.435 | 12.316 |
     | Paired change | | −0.1188 (−9,596 hundredths over 808 games) |
     | 95% interval, team-clustered | | −0.23681 to −0.00071 |

   - **Why it passed:** item 1's rule needs a usable interval whose upper end is strictly below zero.
     The upper end is −0.00071, so it clears the rule by less than a thousandth of a point. A
     slightly worse season would have been inconclusive.
   - **Described:**
     - calibration went from 0.946 to 1.067, so today's model was already close to calibrated in
       2025;
     - ATS on Bovada closing went from 399-390-18 to 402-387-18;
     - the 2025 gain is in line with 2023–24's −0.137.
   - **What's left:**
     - No fresh holdout remains for this item. Any further check would be a 2026 replication, planned
       in advance.
     - Switching the rating on is its own step: live data rules, rebuilding and re-rating the
       rankings, relabeling offense/defense as score-based SRS, and showing all three weights.

   **The 2026 replication, pre-registered 2026-12-10 (signed off by the owner) before any 2026
   efficiency data exists.** Both passes above were narrow, and no efficiency decision has touched
   2026. This is fresh evidence, and it comes before any 2027 projection work. The live efficiency
   weight stays 0, and activation stays a separate owner decision under every outcome.
   - **The two models, frozen:**
     - **Today's model** is `config.yaml` at `fbd5839`.
     - **The arm** changes only `model.blend.eff` to 0.5, so SRS, Elo and efficiency each weigh a
       third, with `efficiency.margin` per_play.
     - No other variant is run.
   - **Completeness, required before the one request.** The request is made only on positive
     evidence that 2026 is over:
     1. The cached 2026 schedule holds a postseason game whose notes name the College Football
        Playoff National Championship. It's completed, with both scores, and it's the season's
        latest game.
     2. The 2026 postseason game files were fetched after its kickoff and are final.
     3. Every 2026 game on file is completed with both scores. If one isn't, the request stops and
        the game is reported.
     4. A dry run lists every 2026 postseason game (date, name, teams, final), with its count next to
        2024's and 2025's 46 as context. The owner confirms that list.
   - **Data:**
     - **2026 efficiency data:** one season call, the 12th item 4 request, allowed only for 2026's
       whole season and only once completeness passes. It's checked like 2019–2025. A missing
       FBS-vs-FBS pair stops the work, and a week check needs the owner's OK.
     - **History:** 2019–2025 games and efficiency data, 2025 included, replayed and never graded.
     - **Lines:** Bovada closing 2026, as the scheduled update cached them.
     - **Pins:** the final 2026 input hashes are recorded when those files exist.
   - **The path:** offline and spread-only (`python -m cfb item4-replication`). The ordinary
     `backtest` can't run this, because its efficiency loader refuses 2025.
     1. Checks that read no 2026 efficiency data.
     2. Both frozen models must reproduce r061 and r062 exactly on 2023–24.
     3. Both models replay 2019–2026 and grade only 2026. No total is computed, stored, printed or
        reported.

     It's recorded as two runs with role notes, each with its full settings and a settings hash. The
     inputs are pinned by commit and by each efficiency file's sha256. The path is tested end to end
     on fictional seasons with the real evaluator before it runs.
   - **Measure:** the paired change in absolute error (arm minus today's model):
     - MAE over every completed 2026 FBS-vs-FBS game, lined or not, with predictions at stored
       precision and a team-clustered 95% interval, in exact hundredths;
     - ATS (described only) on verified Bovada closing lines, with the count.
   - **Outcomes, one reading each:**
     - **Inconclusive:** the interval is unusable, whatever the estimate.
     - **Replication confirmed:** a usable interval whose upper end is strictly below 0.
     - **Directionally consistent:** the estimate is below 0, and the upper end reaches or crosses 0.
       It can inform the 2027 discussion.
     - **Not replicated:** the estimate is 0 or above.

     For context only, not a forecast: past single-season half-widths were about 0.114 (2023),
     0.198 (2024) and 0.118 (2025).
   - **Described, never deciding:** weeks 1–6, week 7 on, the postseason, calibration, ATS, and the
     efficiency diagnostics.
   - **Limits:**
     - It's retrospective: data as of after the season, valued with CFBD's expected-points model.
     - 2026's live rankings stay as published.
