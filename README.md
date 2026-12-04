# Interruption Is Negative Help: A Saved-Effort Currency for Proactive Personalized Assistance

Reference implementation for **SAVE** (Selective Adaptive Value-aware Execution).

**Yixin Su, Zhiyuan Ma, Bing Tian Dai, Yuhua Li, Yueguo Chen, and Rui Zhang.**  
Accepted at **KDD 2027**, Research Track.

## Description

A proactive assistant can save a user steps by executing part of a predicted action sequence. When it executes a wrong step, noticing and undoing the action can cost the user more effort than the correct steps saved. SAVE measures both effects in **saved steps** and chooses how long a prefix to execute, including the option to stay silent.

SAVE-H learns the probability that each successive action stays on track from prefix matches in passive interaction logs. At decision time, it combines these probabilities with the undo cost to choose a commit length. SAVE-P uses the upstream predictor's raw confidences in the same decision rule.

```mermaid
flowchart LR
    Logs["Passive interaction logs"] --> Labels["Prefix-match labels"]
    Labels -->|Train| SAVE["SAVE-H decision layer"]
    Predictor["Upstream action predictor"] -->|Proposed actions| SAVE
    SAVE --> Decision["Execute a prefix or stay silent"]
```

## Repository Contents

| File | Purpose |
| --- | --- |
| [`save.py`](save.py) | SAVE-H, SAVE-P, comparison policies, and evaluation |
| [`config.py`](config.py) | Dataset and output paths |
| [`scale_ft.py`](scale_ft.py), [`scale_seq.py`](scale_seq.py) | Prefix matching for mobile GUI actions and token sequences |
| [`ft_decision_data.py`](ft_decision_data.py), [`ft_run.py`](ft_run.py) | FingerTip-20K decision points and evaluation |
| [`casas_predictor.py`](casas_predictor.py), [`casas_decision_data.py`](casas_decision_data.py), [`casas_run.py`](casas_run.py) | CASAS predictor, decision points, and evaluation |
| [`ac_predictor.py`](ac_predictor.py), [`ac_decision_data.py`](ac_decision_data.py), [`ac_run.py`](ac_run.py), [`ac_refit.py`](ac_refit.py) | AndroidControl predictor, decision points, evaluation, and predictor-refit comparison |
| [`tables.py`](tables.py), [`figs.py`](figs.py) | Tables and figures from frozen-test outputs |

The released code runs on CPU and includes the decision layer and the CASAS and AndroidControl predictors. FingerTip evaluation requires separately generated predictor outputs. Datasets, trained weights, prediction dumps, and the additional analyses in the camera-ready appendices are outside this release.

## Run the Code

### Install the dependencies

Use Python 3.11 and install the packages listed in [`requirements.txt`](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

### Prepare the inputs

- **[CASAS HH](https://casas.wsu.edu/datasets/)**. Place the labeled `hh101.csv` through `hh130.csv` logs in `data/raw/casas-hh/labeled/` or set `APA_CASAS_DIR` to their directory. The predictor reads activity labels and derives room transitions from sensor events.
- **[AndroidControl](https://github.com/google-research/google-research/tree/master/android_control)**. Provide `train-*.parquet` shards in `data/raw/android-control/data/` or set `APA_AC_DIR`. The reader expects `episode_id`, `step_id`, and a `messages` list with the action and screen context fields `assistant`, `active_application`, and `screen_description`.
- **[FingerTip-20K](https://github.com/tsinghua-fib-lab/FingerTip-20K)**. Supply the following files in `results/`. The public FingerTip dataset is the input for the upstream predictor. The decision layer consumes its predictions.

  | File | Required fields |
  | --- | --- |
  | `pred_pstep.shard*.jsonl` | One row per test decision point with `ep`, `user`, `appname`, `isim`, `n_hist`, `gold_len`, `gold` (pairs of `verb` and `content`), `page`, and prediction arms `A`, `B`, and `T`. Each arm has `pred` (pipe-separated `verb:content` steps), `conf`, and `step_conf`. Arm `T` supplies the trained actor predictions. |
  | `train.jsonl` | One row per training episode with `user`, `appname`, `page`, and `gold`. The builder uses these earlier episodes as retrieval history. |

### Build and evaluate decision points

Run the builders for the domains whose inputs you have prepared.

```bash
python ft_decision_data.py
python casas_decision_data.py
python ac_decision_data.py
```

Run each evaluator on the validation split first to write its configuration. Then repeat the same command with `--test` to evaluate on the frozen split. The commands below cover the settings used by the table and figure scripts.

```bash
python ft_run.py

for granularity in room_trans activity; do
  for scale in strict skip; do
    python casas_run.py --gran "$granularity" --scale "$scale"
  done
done

for scale in skip strict; do
  python ac_run.py --scale "$scale"
done
```

For the AndroidControl predictor-refit comparison, run `python ac_refit.py --scale skip` followed by `python ac_refit.py --scale skip --test`.

### Generate tables and figures

Once the evaluation reports are available, run the following commands. The table script writes `results/tables.md`. The figure script writes the threshold-recession, Pareto, and deployment plots to `figs/`.

```bash
python tables.py
python figs.py
```

## Cite the Paper

```bibtex
@inproceedings{su2027save,
  title     = {Interruption Is Negative Help: A Saved-Effort Currency for Proactive Personalized Assistance},
  author    = {Su, Yixin and Ma, Zhiyuan and Dai, Bing Tian and Li, Yuhua and Chen, Yueguo and Zhang, Rui},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027},
  note      = {Accepted}
}
```
