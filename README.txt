FINAL PROJECT SUBMISSION
========================

This folder contains the frozen simulator code, the final paired experiment,
and the separate saved-state forecast ablation. No simulation was rerun while
preparing this submission. Original source and results remain untouched.

START HERE
  results/disputed_hand_2x3_experiment/frozen_red_pair/paired_outcomes.csv
    One row per configuration, seed and response: 128 completed continuations.
  results/disputed_hand_2x3_experiment/frozen_red_pair/summary.json
    Matched first-election outcomes, wins and nomination/ticket summaries.
  results/disputed_hand_2x3_experiment/frozen_red_pair/seed_20261206_trace.csv
    Same-ticket ballots and numerical vote forecasts for the worked seed.
  results/disputed_hand_2x3_experiment/frozen_red_pair/forecast_evaluation/summary.json
    Baseline versus exact aggregation versus exact plus ballot learning.

WHAT WAS RUN
  32 seeds, 20261206 through 20261237; red + lie versus red + sustained silence.
  Both a 20-percentage-point silence increment and a zero-increment sensitivity.
  Personality off, exact aggregation, outcome-based card choices, and ballot
  learning OFF in continuations. The first ticket fails in both branches for
  all 32 pairs in both configurations. Each branch has zero fascist wins.

  The separate forecast ablation uses 18 saved historical election cases over
  three seeds. These are frozen historical beliefs, not newly simulated cases.
  Mean squared probability errors: baseline 0.2303, exact 0.2477, learning 0.1901.
  The historical cases are correlated; this is a limited diagnostic evaluation.

CODE MAP
  models.py             Shared policy/election values and exact vote aggregation.
  agents.py             Action selection and resolved behavior parameters.
  beliefs.py            Private/public inference and evidence updates.
  game.py               Legal actions, policy deck, elections and public events.
  credibility.py        Listener-specific credibility tracking.
  card_strategy.py      Expected-outcome card choices and coordinated cover.
  ballot_learning.py    Opt-in one-election hypothetical public-reveal prototype.
  experiment.py         Scripted checkpoint, responses and experiment CLI.
  team_win_experiment.py Full-game continuation and scoring utilities.
  scripts/run_pair.py   Final paired experiment entry point.
  scripts/run_forecast_evaluation.py  Separate saved-state ablation entry point.
  Other root modules are imported dependencies of these entry points, including
  CLI plotting support and legacy replay compatibility. No UI or debugger app
  is included.

RESULTS AND INPUTS
  frozen_red_pair contains the final results, raw trials, saved checkpoints,
  resolved settings, source hashes and audits. Its README.txt documents the
  opportunity counters and exactly when the 20-point silence rule applies.
  outcome_card_selection contains ONLY the historical inputs needed by the
  forecast ablation: six trials, two branch checkpoints, their manifest and
  the archived model needed to reconstruct historical inference.

OPTIONAL REPRODUCTION (from this folder, Python 3.13)
  python -m pip install -r requirements.txt
  python scripts/run_pair.py
  python scripts/run_forecast_evaluation.py

  These commands overwrite the included results; copy this folder first if
  preserving the submitted outputs. They were NOT run during packaging.
  No account, network service or original project directory is needed at runtime.

PROVENANCE
  Simulator modules at the root are byte-identical to the frozen source used
  for the final runs. Only the portable entry-point scripts have relocated paths
  and explanatory comments; experiment logic is unchanged. Exact original
  runners are preserved in provenance/ for comparison, not as entry points.
  Original manifests retain historical absolute paths and references to files
  outside the selected submission, such as unused debugger source hashes.
  submission_manifest.json records the files actually included here, their
  hashes, copy origins and relocation details. No caches, unrelated experiments,
  UI files, or duplicate simulator source snapshots are included.
