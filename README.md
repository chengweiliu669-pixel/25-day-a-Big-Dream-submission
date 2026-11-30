25-day-a-Big-Dream · 比赛代码与复现资料
团队：OscarZH2005030 · JaydenWang9 · chengweiliu669-pixel

本仓库汇总了四个任务的模型代码、成绩记录、复现说明和提交工具，内容来自原仓库的 main、oscar/task1-training-stack 和 task4-reproducible-odme-20261027 分支。

整理过程中未修改原仓库及其历史。导入文件保留原有的人类提交记录、许可证和作者归属，统一了三位成员的 GitHub 身份，并移除了 AI 共同作者尾注。具体来源见[导入记录](provenance/history-import.json)。
当前成绩
以下均为本地评估结果，不代表 Kaggle 隐藏测试成绩或比赛总分。不同任务、数据范围和评估口径的成绩不能直接比较。
任务	可核实的成绩	评估范围与说明
Task 1	S_state = 0.943117149015	55天、十个道路方向，共6,636,705个目标。在原0.9428模型基础上加入质量与真实邻居时序修正；新模型需显式指定 --bundle，默认仍使用原模型。
Task 2	代理 Overall IoU = 0.827225403	二月367个窗口；采用 early_full Onset 和六时距残差 Ongoing。两部分得分分别为0.776032314和0.878418492。
Task 3	暂无完整官方 S_physics	直接评估 Task 1 的状态输出。历史诊断中，LightGBM 的 FD 代理最高，为0.990807391；A_dynamic_fixed 的 LWR 代理最高，为0.101851360。两项来自不同模型，不能合并为同一模型的成绩。
Task 4	S_link = 0.999939410001	在 validation 公开合成计数上评估。private 公开计数对应得分为0.999923233550。S_link 仅占 Task 4 总分的25%。


Task 1 留出集和 Task 2 二月数据已多次用于模型开发。Task 1 的新旧两套模型均未获得完整物理分，历史 FD/LWR 结果也不代表它们的物理表现。Task 4 的 S_od、S_dev 和 S_attr 真值未公开，因此无法在本地核实完整得分。

[完整分数表 CSV](scores/best-scores.csv) · [JSON](scores/best-scores.json) · [提交步骤](SUBMISSION.md)
11月2日更新
Task 1 新增本地候选模型。 在相同55天、十个道路方向的评估中，S_state 从0.942828632提升至0.943117149，十个方向均有改善，按日增益区间为正，积累量变化 MAE 代理指标下降2.02%。这次更新未获得新的官方总分或物理分，也未上传 Kaggle。原默认模型、Task 2 和最佳 Onset 模型均保持不变。

[权重、独立推理入口与验收结果](experiments/task1/best_quality_spatial_094312_20261102/README.md)

完成0.81总分审计与提交对照。 本轮补齐了 Task 2 官方模板导出器，并完成四组实际训练和单任务对照，但未找到通过验收的替换模型，因此保留原模型及默认配置。完整6,980,503行提交文件可在报告中下载。

[审计报告、训练结果与提交下载](experiments/submission_audit_20261102/README.md)
复现入口
- Task 1： [完整复现说明](experiments/task1/best_road_combination_20261026/reproduction/README_完整复现.md) · [发布权重复评分](experiments/task1/best_road_combination_20261026/reproduction/acceptance/published-full55-evaluation.json)。原模型历史记录为0.942828632692，发布权重实际复算为0.942828631970，两者相差约7.23e-10，成绩表采用复算值。代码和权重下载器保留原目录结构。
- Task 2： [默认 horizon 方案](experiments/task2/best_overall_082723_horizon_20261031/README.md)。依赖的0.82639父模型、0.81796 Onset 和 R127 复现目录均已保留，R127 完整父链需从原 Release 下载。同一 horizon 模型在旧410窗口上的得分为0.772054927；另一个 [shadow 候选](experiments/task2/shadow_pending_dedup_20261031/README.md)在12月至2月去重后的1479窗口上得分为0.790893192093。这些结果采用不同评估范围，分别记录。
- Task 3： [十方向 FD/LWR 代理结果](experiments/task3/ten_dir_fd_lwr_proxy.csv) · [Oscar 报告](docs/TASK3_Oscar_LightGBM_报告_CN.md)。报告中的单走廊三月 FD=0.992333 与十方向诊断范围不同，不直接排名。Task 3 使用 Task 1 的输出，无需额外预测文件。
- Task 4： [实验与复现说明](experiments/task4/robust_odme_20261027/README.md) · [validation 基准分](experiments/task4/robust_odme_20261027/outputs/official_validation_link_score.csv) · [数据性质更正](experiments/task4/robust_odme_20261027/DATA_VALIDATION_CORRECTION.md)。默认提交继续使用冻结基准。v11 在人工 evaluation 上的综合得分0.707161892290仅作为研究记录，不能据此认定其在隐藏测试上更好。
