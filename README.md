# genterp

A generative model of coded health records, and a transcoder for looking inside it.

Each person is a sequence of coded events (diagnoses, drugs, labs, procedures,
visits) at known ages. A causal transformer reads the history, and a marked
temporal point process head predicts what comes next:

- **when**: a log-normal mixture over the time to the next event
- **what**: a softmax over codes, conditioned on that time
- **value**: a Student-t for numeric results

The end of observation enters the likelihood as right-censoring: the model is
asked for the probability that nothing more happened by then. Only the window
that reaches the end of a record carries this term.

## Data

Built for the All of Us Researcher Workbench. `scripts/aou_etl.py` reads the
OMOP tables from BigQuery and writes, inside the workspace:

| file | content |
| --- | --- |
| `events.parquet` | one row per event: subject, time, atom, value, role |
| `subjects.parquet` | row range, sex, birth, end of observation, split |
| `vocab.json` | code to atom, rare codes collapsed to a common ancestor |
| `atom_registry.json` | the number of each atom, which later runs keep |
| `value_stats.json` | median and spread per atom, training split only |

Subjects are split 70/10/20 into train, validation and test by a hash of their
id. This repository contains no participant data. Do not add any: keep outputs,
checkpoints and notebooks with results inside the workspace.

## Run

In a workspace with a GPU:

```sh
bash run.sh
```

It updates the checkout, installs dependencies with `uv`, runs the ETL if its
outputs are missing, trains, and trains the transcoder. Read the script first:
it stops earlier genterp processes and fast-forwards from `main`.

During training, the loss and the C-index of a validation sample are logged.
The test set is scored only by hand:

```sh
uv run python -m genterp.eval_cindex
uv run python -m genterp.eval_rollout
```

## Evaluation

`genterp.eval_cindex` places a landmark in each test subject's record, scores
disease risk over the following window and reports Harrell's C for people who
had not had the disease by the landmark. The score is a ranking, not a
calibrated probability. `genterp.eval_rollout` estimates the same risks by
simulating futures.

Known limits:

- The landmark needs enough follow-up after it, so people who leave the data
  early are not evaluated.
- The C-index score freezes the history at the landmark.
- Diseases of one sex are scored over everybody, which makes them look easier to
  predict than they are.
- Codes recorded at the same instant are not modelled jointly.

## Develop

```sh
uv sync
uv run pytest -q
```

The tests use synthetic records and need no credentials.
