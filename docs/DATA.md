# Data

## Sources

| Source | What | Licence | Used for |
|---|---|---|---|
| [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset), commit `e47fbd5` | HandHQ: anonymised online no-limit hold'em hand histories, PokerStars $0.10/$0.25 (folder `PS-2009-07-01_2009-07-23_25NLH_OBFU`, 4,379 files, 4.36M hands) | MIT | real-data studies (RQ1-RQ4) |
| same | HandHQ PokerStars $0.25/$0.50 (folder `PS-2009-07-01_2009-07-23_50NLH_OBFU`, 1,231 files, 1.23M hands), downloaded only after the replication plan was committed | MIT | the pre-registered tests of the hybrid: H6 (1-6 July) and H7-H9 (7-20 July); after them, the exploratory EXP-FIXED-SHARE re-used the same windows |
| same | HandHQ PokerStars $1/$2 (folder `PS-2009-07-01_2009-07-23_200NLH_OBFU`, 1,198 files, 843 MB), downloaded only after the H10-H13 plan was committed | MIT | the pre-registered test of the fixed type with its own tilt only: H10-H13 (1-18 July) |
| same | Pluribus: the 10,000 six-handed hands of Brown & Sandholm (2019), every hole card recorded | MIT | full-information bluff/value study, replay |
| simulation | synthetic opponents with known hidden states (`mindreader.sim`) | this repository | RQ1-RQ5 with ground truth |

The PHH format is described at https://phh.readthedocs.io. Raw files are **not** in this repository; the processed
decision tables are not either (they are rebuilt deterministically).

## Rebuilding

```sh
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/uoftcprg/phh-dataset.git data/raw/phh-dataset
git -C data/raw/phh-dataset sparse-checkout set --no-cone '/data/pluribus/' '/data/handhq/PS-2009-07-01_2009-07-23_25NLH_OBFU/' '/data/handhq/PS-2009-07-01_2009-07-23_50NLH_OBFU/' '/data/handhq/PS-2009-07-01_2009-07-23_200NLH_OBFU/' '/LICENSE' '/README.md'
git -C data/raw/phh-dataset checkout main          # about 5.3 GB (3.6 GB for $0.10/$0.25, 0.8 GB each for $0.25/$0.50 and $1/$2)
python -m mindreader.datasets.phh_build --raw data/raw/phh-dataset --out data/processed --workers 8 --source all   # ~15-25 min
```

`--source both` builds the main study's data only (Pluribus and $0.10/$0.25); `--source handhq50` builds the
replication stake alone, `--source handhq200` the $1/$2 stake of H10-H13.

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
* **Replication stake ($0.25/$0.50).** Same build. Here 6-max tables run through 20 July (394,679 6-max hands of
  1,230,390 read), but the pre-registered replication uses 1-6 July only, like the main study: **109,310 hands, 970,566
  decisions, 6,853 players**. The stake is about sixteen times thinner than $0.10/$0.25, so only 33 players have 300
  hands in both the training and the test days. The 7-20 July hands (**285,369 hands, 2,515,060 decisions**) were held
  back until the decomposition test (H7-H9) was pre-registered; it uses 7-18 July in two 6-day windows, and its secondary
  long window all of 7-20 July.
* **$1/$2 (H10-H13).** Same build. Downloaded only after its plan was pushed (commit `4e55018`); before the test ran,
  only these counts were looked at. 6-max tables run through 20 July (578,216 6-max hands of 1,197,459 read, 4,623,530
  decisions; 436 "fold when checking was free"); the test uses 1-18 July: **523,827 hands, 4,192,542 decisions**, about
  29,000 hands a day, from 12,751 players (median 43 hands; counted after the test). More regulars play here than at
  $0.25/$0.50: 100 to 119 players per window have 300 hands in both its training and its test days.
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
20261129. The replication uses the same days on its own stake, with seed 20261204 (docs/PREREGISTRATION_HYBRID.md).
The decomposition test shifts the same 3/1/2-day pattern to 7-12 and 13-18 July, with seed 20090718
(docs/PREREGISTRATION_DECOMPOSITION.md). The fixed-type test applies it to 1-6, 7-12 and 13-18 July of $1/$2, with seed
20090723 (docs/PREREGISTRATION_FIXED_TYPE.md).
