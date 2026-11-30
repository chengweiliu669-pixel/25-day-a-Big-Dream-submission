# 25-day-a-Big-Dream

This repository brings together model code, score records, reproduction instructions, and submission tools for the competition's four tasks.

Team: [OscarZH2005030](https://github.com/OscarZH2005030) · [JaydenWang9](https://github.com/JaydenWang9) · [chengweiliu669-pixel](https://github.com/chengweiliu669-pixel)

## Current Scores

> All results below are from local evaluations. They do not represent Kaggle hidden-test scores or the overall competition score. Results from different data ranges or evaluation protocols are not directly comparable.

| Task | Verifiable Score | Notes |
| --- | ---: | --- |
| Task 1 | **S_state = 0.943117149015** | Evaluated over 55 days and ten road directions, covering 6,636,705 targets. Adds quality-based and actual-neighbor temporal corrections with two seeds to the original 0.9428 model. The new model requires an explicit `--bundle` argument; the original model remains the default. |
| Task 2 | **Proxy Overall IoU = 0.827225403** | Evaluated on 367 February windows, using early_full Onset and six-horizon residual Ongoing. Onset: 0.776032314; Ongoing: 0.878418492. |
| Task 3 | **No complete official S_physics available** | Evaluated using Task 1 state outputs. In historical diagnostics, LightGBM achieved the highest FD proxy of 0.990807391, while A_dynamic_fixed achieved the highest LWR proxy of 0.101851360. These results come from different models and cannot be combined. |
| Task 4 | **S_link = 0.999939410001** | Based on publicly available synthetic counts for validation. The score calculated from publicly available private-split counts is 0.999923233550. S_link accounts for only 25% of the total Task 4 score. |

Evaluation scope:

- The Task 1 holdout set and Task 2 February data have been used repeatedly during model development.
- Neither the Task 1 0.9431 candidate nor the original 0.9428 model has a corresponding complete physics score. Historical FD/LWR results do not establish the physics performance of either model.
- Ground truth for Task 4's S_od, S_dev, and S_attr is not public, so the complete score cannot be verified locally.

[Full Score Table (CSV)](scores/best-scores.csv) · [Machine-Readable JSON](scores/best-scores.json) · [Submission Instructions](SUBMISSION.md)

## Latest Updates

### 2026-11-02: New Local Candidate for Task 1

Under the same evaluation covering 55 days and ten road directions, S_state improved from **0.942828632** to **0.943117149**. All ten directions improved, the daily gain interval was positive, and the accumulation-change MAE proxy decreased by **2.02%**.

The new candidate has not been uploaded to Kaggle and has no corresponding new official overall score or complete physics score. The original default parent-model chain, Task 2, and the best Onset model remain unchanged. Using the new candidate requires an explicit `--bundle` argument.

[Weights, Standalone Inference Entry Point, and Full Acceptance Results](experiments/task1/best_quality_spatial_094312_20261102/README.md)

### 2026-11-02: Completed Audit of the 0.81 Overall Score and Submission Comparisons

Added a Task 2 exporter matching the official submission template, completed four training runs, and introduced comparison configurations that allow task replacements to be controlled independently. No replacement model passed acceptance checks in this round, so the original models and default configuration were retained. No new official overall score is claimed.

The report includes a downloadable submission file containing all **6,980,503 rows**.

[Audit Report, Training Results, and Submission Files](experiments/submission_audit_20261102/README.md)

## Reproducing Each Task

### Task 1

- [Full Reproduction Instructions](experiments/task1/best_road_combination_20261026/reproduction/README_完整复现.md)
- [Re-evaluation of the Released Weights](experiments/task1/best_road_combination_20261026/reproduction/acceptance/published-full55-evaluation.json)
- [0.9431 Candidate Details](experiments/task1/best_quality_spatial_094312_20261102/README.md)

The original model's historical score was 0.942828632692. Re-evaluating the released weights produced 0.942828631970, a difference of approximately 7.23e-10. The score table uses the re-evaluated value. The code and weight downloader retain the original relative directory structure.

### Task 2

- [Default Horizon Configuration](experiments/task2/best_overall_082723_horizon_20261031/README.md)
- [Shadow Candidate Details](experiments/task2/shadow_pending_dedup_20261031/README.md)

The default configuration depends on the sibling 0.82639 parent model, 0.81796 Onset model, and R127 reproduction directory. The repository preserves the corresponding dependency tree. The complete R127 parent-model chain must be downloaded from the original Release.

Results from different evaluation scopes are recorded separately:

| Configuration | Evaluation Scope | Proxy Overall IoU |
| --- | --- | ---: |
| Default horizon | 367 February windows | 0.827225403 |
| Same horizon model | Original 410-window set | 0.772054927 |
| Shadow candidate | 1,479 deduplicated windows from December through February | 0.790893192093 |

### Task 3

- [FD/LWR Proxy Results Across Ten Directions](experiments/task3/ten_dir_fd_lwr_proxy.csv)
- [Oscar's Report](docs/TASK3_Oscar_LightGBM_报告_CN.md)

Task 3 directly uses Task 1 state outputs and requires no additional prediction file.

The single-corridor March FD score of 0.992333 in the report uses a different evaluation scope from the holdout diagnostics across all ten directions, so the results are not ranked together. The historical best FD and LWR values come from different models and are not combined into a single configuration's score.

### Task 4

- [Full Experiments and Reproduction Instructions](experiments/task4/robust_odme_20261027/README.md)
- [Validation Baseline Score](experiments/task4/robust_odme_20261027/outputs/official_validation_link_score.csv)
- [Correction Regarding the Nature of the Data](experiments/task4/robust_odme_20261027/DATA_VALIDATION_CORRECTION.md)

The default submission uses a frozen solver baseline equivalent to the official objective. The v11 composite score of 0.707161892290 on the artificial evaluation set is retained only as a research record; it does not establish better performance against hidden ground truth.

## Repository Layout

- `experiments/task1/`: frozen Task 1 model, optional quality/spatial candidate, inference and reproduction pipeline.
- `experiments/task1_t1_dynamic_20261021/`: training implementation and historical diagnostics used by Task 1/3.
- `experiments/task2/`: queue models, parent-model dependencies, evaluation code and results.
- `experiments/task3/`: physics proxy evaluation code and diagnostic results.
- `experiments/task4/`: ODME solver, experiments, predictions and evaluation results.
- `experiments/submission_audit_20261102/` and other submission experiments: export verification and controlled submission results.
- `tools/`: standalone Task 1 and Task 2 prediction exporters.
- `scores/` and `docs/`: score evidence and technical reports.

Keep the original relative paths: model packages import code and weights from sibling directories. Large weights and the complete R127 parent chain must be downloaded from the Releases linked in the reproduction instructions. Competition data is not included.

## Source Attribution

Selected files originate from the original repository's `main`, `oscar/task1-training-stack`, and `task4-reproducible-odme-20261027` branches. Upstream licenses and in-file author attribution are retained.

[Source and Import Record](provenance/history-import.json)
