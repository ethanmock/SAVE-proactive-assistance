# SAVE: pricing proactive interventions from the log

Reference code for the main experiments. A proactive assistant, at each decision
point, may pre-execute the next few steps of a task or stay silent. **SAVE** scores
every intervention by its **net saved effort** -- steps saved on a correct
continuation minus the undo cost of a wrong one -- under a deterministic,
replayable **prefix-match scale**. The learnable decision layer, **SAVE-H**, models
per-step *hazards* (the chance the next pre-executed step is still on-track) and
commits as long as the surviving-correct probability clears a cost-derived
threshold `theta = c_undo / (1 + c_undo)`.

The same decision layer is evaluated on three independent domains, each with its
own upstream predictor treated as a fixed environment shared by all methods:

| domain | upstream predictor | token |
| --- | --- | --- |
| **FingerTip-20K** (mobile GUI) | LoRA-fine-tuned LLM actor | `action:content` |
| **CASAS HH** (smart home) | per-home back-off Markov | activity / room transition |
| **AndroidControl** (GUI) | element-level count model | a11y element token |

The headline result is `SAVE-H` versus a ladder of ablations (direct-reward
regression, learned gate + fixed `K`, Platt + product rule, raw-confidence SAVE-P)
and external rules (flat-`K`, always-act, confidence gates), scored by
cluster-bootstrap paired differences under a frozen-test protocol.

This release is the **decision layer plus the two non-LLM predictors**, and is
**CPU-only** (scikit-learn / numpy). The FingerTip LLM actor that generates the
FingerTip predictions is described here but not included; the FingerTip decision
layer consumes its output files (schema below), symmetric with how the CASAS and
AndroidControl paths start from their raw datasets.

## Requirements

- Python 3.11, `pip install -r requirements.txt`. No GPU is required.
- Data paths are centralized in `config.py` and overridable by environment
  variable: `APA_CASAS_DIR`, `APA_AC_DIR`.

## Data

All three datasets are public and downloaded separately; nothing is redistributed
here.

**CASAS HH** (smart home; `data/raw/casas-hh/labeled/`). The publicly released WSU
CASAS "HH" single-resident homes: 30 labeled CSV logs `hh101.csv ... hh130.csv`,
one home per file, each line `date,time,sensor,message,label=...`.
`casas_predictor.py` reads the activity `begin` events; room streams are derived
from the same files' `ON` events.

**AndroidControl** (GUI; `data/raw/android-control/data/`). The publicly released
AndroidControl episodes, as `train-*.parquet` shards whose rows carry
`episode_id` / `step_id` / a `messages` list with `assistant` (the JSON action),
`active_application`, and `screen_description` (the a11y proto text).

**FingerTip-20K** (mobile GUI). Publicly available (hosted on Kaggle). The upstream
predictor is not shipped; instead the FingerTip decision layer reads two JSONL
files that any next-action-path predictor over FingerTip can produce, placed in
`results/`:

- `pred_pstep.shard*.jsonl` -- one line per test decision point. Required fields:
  `ep`, `user`, `appname`, `isim`, `n_hist`, `gold_len`, `gold` (list of
  `[verb, content]` gold steps), `page` (list of visible element strings), and per
  arm `A` / `B` / `T` an object `{pred: "verb:content|verb:content|...", conf: float,
  step_conf: [float, ...]}`. Arm `T` is the trained actor used for the headline.
- `train.jsonl` -- one line per training episode, fields `user`, `appname`, `page`,
  `gold`; used only to build the retrieval-history features.

## Pipeline

Outputs go to `results/` (git-ignored); figures to `figs/`.

### 1 -- Build decision points

```bash
python ft_decision_data.py        # FingerTip  -> results/ft_points.jsonl
python casas_decision_data.py     # CASAS 2x2  -> results/casas11_points_{activity,room_trans}.jsonl
python ac_decision_data.py        # AndroidControl -> results/ac11_points.jsonl
```

`casas_predictor.py` and `ac_predictor.py` hold the two non-LLM predictors and are
imported by the builders (run either directly for a standalone predictor sanity
check). `ft_decision_data.py` reads the FingerTip predictor outputs described above.

### 2 -- Learn and evaluate the decision layer

Each `*_run.py` selects everything on the validation half by default; `--test`
touches the frozen test half once (gates P1--P4, tiers, strata).

```bash
python ft_run.py                  # validation;  then:  python ft_run.py --test
for g in room_trans activity; do for s in strict skip; do
  python casas_run.py --gran $g --scale $s          # then: add --test
done; done
for s in skip strict; do python ac_run.py --scale $s ; done     # then: add --test
python ac_refit.py --test         # predictor-refit robustness (validation-half counts only)
```

### 3 -- Tables and figures

```bash
python tables.py                  # -> results/tables.md
python figs.py                    # -> figs/{fig_recession,fig_pareto,fig_deploy}.{pdf,png}
```

## Script -> paper artifact map

| script | produces | paper artifact |
| --- | --- | --- |
| `save.py` | the SAVE-H hazard model + the full ablation/opponent ladder + P1--P4 gates | method (Section "The SAVE Framework") |
| `ft_run.py` / `casas_run.py` / `ac_run.py` | per-domain frozen-test reports | three-domain **main table**; **gates** table |
| `tables.py` (T1/T2/T4) | main table, gates, threshold recession | Tables `main`, `gates`, `recession` |
| `figs.py` | recession / Pareto / deployment figures | Figures `recession`, `pareto`, `deploy` |
| `ac_refit.py` | AndroidControl predictor-refit re-run | the refit robustness table |

## Layout

```
config.py               central data paths (env-overridable)
scale_ft.py             FingerTip prefix-match scale (fuzzy content)
scale_seq.py            token-sequence prefix-match scale (CASAS / AndroidControl)
save.py                 SAVE decision layer: hazard model + ladder + gates (domain-agnostic)
ft_decision_data.py     FingerTip decision points + features + half split
ft_run.py               FingerTip validation / frozen test
casas_predictor.py      CASAS back-off Markov predictor + token streams
casas_decision_data.py  CASAS decision points (2 granularities x 2 scales)
casas_run.py            CASAS validation / frozen test
ac_predictor.py         AndroidControl element tokenizer + count predictor
ac_decision_data.py     AndroidControl decision points
ac_run.py               AndroidControl validation / frozen test
ac_refit.py             AndroidControl predictor-refit robustness
tables.py               machine-generated result tables
figs.py                 result figures
```
