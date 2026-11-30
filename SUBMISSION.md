# Submission Instructions

This workflow rebuilds the default submission from model outputs. The expected total is **6,980,503 rows**: Task 1 state 6,735,795; Task 2 queue 174,000; Task 4 path flow 70,708. Task 3 reuses Task 1 state outputs.

## 1. Prepare data and weights

Obtain the authorized competition `kaggle_public` data. Download the published Task 1 weights following the [Task 1 reproduction guide](experiments/task1/best_road_combination_20261026/reproduction/README_完整复现.md), and the complete ConditionalPosition-R127 parent chain following the [Task 2 guide](experiments/task2/best_overall_082723_horizon_20261031/README.md). Install the dependencies documented for each task and verify the package manifests.

Preserve the original relative paths under `experiments/`. Keep raw data and credentials outside Git. Replace the example paths below with your own paths. Commands run from the repository root unless a different directory is specified.

## 2. Generate Task 1 state predictions

Run from `experiments/task1/best_road_combination_20261026`:

```bash
python -X utf8 reproduction/pipeline.py submit --data-root /data/kaggle_public --work-dir /results/task1 --device cuda
```

CPU inference is supported with `--device cpu`. Expected validation/private total: **6,735,795 rows**, saved under `/results/task1/submissions`.

The original 0.9428 model remains the default. To use the optional 0.9431 candidate, explicitly pass `--bundle ../best_quality_spatial_094312_20261102` and follow its [instructions](experiments/task1/best_quality_spatial_094312_20261102/README.md).

## 3. Export Task 2 official queue templates

Run from the repository root:

```bash
python -X utf8 tools/export_task2_horizon_official.py --data-root /data/kaggle_public --package /models/ConditionalPosition-R127 --output /results/task2 --split both
```

The exporter generates the default horizon predictions and the frozen R127/smooth comparison variants. Keep the sibling `best_overall_082815_smooth_20261101` directory as well as the horizon model's parent dependencies. The exporter requires the complete R127 Release package.

For the default submission, use `/results/task2/horizon082723_validation_queue.csv` and `/results/task2/horizon082723_private_queue.csv`. Each contains **87,000 rows** with columns `panel,window_id,timestamp,link_id,queue_pred`. Queue values must be binary. Check `/results/task2/verification.json` before merging. Historical evaluation outputs are not substitutes for these official-template exports.

## 4. Prepare Task 4 path flows

The default uses the frozen baseline at `experiments/task4/robust_odme_20261027/outputs/task4_path_flow.csv`, with **70,708 rows** across validation/private. Confirm that its input manifest matches your official data. To rebuild and verify, run from `experiments/task4/robust_odme_20261027`:

```bash
python reproduce.py --release-root /data/kaggle_public --stage baseline
python reproduce.py --release-root /data/kaggle_public --stage verify
```

`--stage latest` generates the v9 research candidate. Other research variants do not automatically replace the default baseline.

## 5. Merge and validate

Run from the repository root:

```bash
python -X utf8 experiments/task1/best_road_combination_20261026/reproduction/merge_submission.py \
  --data-root /data/kaggle_public \
  --state-dir /results/task1/submissions \
  --queue /results/task2/horizon082723_validation_queue.csv \
  --queue /results/task2/horizon082723_private_queue.csv \
  --odme experiments/task4/robust_odme_20261027/outputs/task4_path_flow.csv \
  --output /results/submission.csv
```

In PowerShell, put the command on one line or use PowerShell backtick line continuations instead of Bash backslashes.

Output columns: `submission_id,task,speed_kmh,flow_vph,queue_pred,path_flow`. Rows follow `submission_key.csv` order. The merger rejects missing, duplicate or extra predictions, non-finite values, negative path flows, and non-binary queue values. Upload to Kaggle only after validation passes.

## Existing reproduction evidence

The [submission audit](experiments/submission_audit_20261102/README.md) records a historical full inference run, strict merge, official merger comparison, checksums, and downloadable submissions. Those records do not represent a new run on your machine or a new official score. Reproduction requires the external competition data and released weights. Full hidden-test S_queue, S_physics, S_ODME and the overall competition score require official evaluation.
