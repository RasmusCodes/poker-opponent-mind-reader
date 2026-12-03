# Data

## Sources

| Source | What | Licence | Used for |
|---|---|---|---|
| [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset), commit `e47fbd5` | HandHQ: anonymised online no-limit hold'em hand histories, PokerStars $0.10/$0.25 (folder `PS-2009-07-01_2009-07-23_25NLH_OBFU`, 4,379 files, 4.36M hands) | MIT | real-data studies (RQ1-RQ4) |
| same | Pluribus: the 10,000 six-handed hands of Brown & Sandholm (2019), every hole card recorded | MIT | full-information bluff/value study, replay |
| simulation | synthetic opponents with known hidden states (`mindreader.sim`) | this repository | RQ1-RQ5 with ground truth |

The PHH format is described at https://phh.readthedocs.io. Raw files are **not** in this repository; the processed
decision tables are not either (they are rebuilt deterministically).

## Rebuilding

```sh
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/uoftcprg/phh-dataset.git data/raw/phh-dataset
git -C data/raw/phh-dataset sparse-checkout set --no-cone '/data/pluribus/' '/data/handhq/PS-2009-07-01_2009-07-23_25NLH_OBFU/' '/LICENSE' '/README.md'
git -C data/raw/phh-dataset checkout main          # about 3.7 GB
python -m mindreader.datasets.phh_build --raw data/raw/phh-dataset --out data/processed --workers 8   # ~10-20 min
```

`data/processed/<source>/manifest.json` records the upstream commit, the SHA-256 of every input file, counts and
replay issues.

## What the build keeps

* **6-max tables only** (`seat_count == 6`): positions then mean the same thing in every hand. In this folder 6-max
  tables exist on 1-6 July 2009 only (from 7 July the folder holds 9-handed tables), so the real-data study covers six
  days: **1,790,777 hands, 15,460,293 decisions, 36,740 players** (median 49 hands per player; 3,394 players with ≥ 500).
* One row per voluntary decision with its full situation (`path`), the action, legal actions, amounts in big blinds,
  hole cards when known (showdowns), the made-hand percentile and strength bucket at that point, and the player's net
  result for the hand.
* About 12,500 hands occur in two source files; loaders keep one copy per (hand id, player, decision number).
* 16,249 actions were "fold when checking was free"; they are recorded as folds for the betting state but are not
  decisions in the model (a fold is not a legal symbol when checking is free).

## Known data issues and how they are handled

* **`winnings` in HandHQ is unreliable**: missing or all zeros in most hands even when someone won. The per-hand net
  result is therefore reconstructed from the actions: the last player standing takes the pot; at showdown the best shown
  hand takes it (ties split; side pots and rake are ignored); hands that cannot be settled get no net result. Pluribus
  files carry exact finishing stacks, which are used instead. Only the exploratory tilt study uses the net result.
  (A first build took `winnings` at face value and did not return uncalled bets; the decision columns of the rebuilt
  tables were verified identical row by row, so no other result changed: `scripts/compare_processed.py`.)
* **Hole cards are known only at showdown** in HandHQ, so strength buckets exist for about 15% of decisions, and they are
  a selected sample (bets that win uncontested are never shown). The Pluribus study measures that selection.
* **Hand strength** is a made-hand percentile against random holdings on the current board (no runouts): draws count
  as weak. It is the same definition everywhere (simulator, replay, models).
* **Anonymised ids** are the dataset's own; the same id means the same player within a site.

## Splits (fixed in docs/PREREGISTRATION.md)

train 1-3 July · validation 4 July · test 5-6 July (ET timestamps in the source). Cohorts are drawn with numpy seed
20261129.
