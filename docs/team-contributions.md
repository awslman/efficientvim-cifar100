# 团队分工与个人贡献核查表（单人小组）

本组实际人数为 **1 人**：麦俊荣（学号 `202425310816`，专业班级 `24级计算机8班`）。四个课程角色（项目协调、数据与评测、模型与训练、实验与写作）全部由本人承担，无其他小组成员。

仓库：<https://github.com/awslman/efficientvim-cifar100>（默认分支 `main`，PR 均通过 GitHub Actions CI 后 Squash 合入；历史提交作者已统一为 `awslman <weproliferate@163.com>`）。

## 1. 角色与贡献核查表

| 姓名 / 学号 | 负责角色 | 具体工作（模块 / 脚本 / 实验 / 章节） | 可核查证据（文件路径、commit、PR 链接） |
| --- | --- | --- | --- |
| 麦俊荣 / 202425310816 | 项目协调 | 选题论证与立项书、官方仓库与第三方许可证审计（固定 commit `304340c…`、MIT LICENSE）、依赖与环境搭建、Git 分支/PR/标签流程与 CI 门禁维护、README/CONTRIBUTING 编写 | Issue [#1](https://github.com/awslman/efficientvim-cifar100/issues/1)–[#8](https://github.com/awslman/efficientvim-cifar100/issues/8)；PR [#9](https://github.com/awslman/efficientvim-cifar100/pull/9)（`1d934b6`）、[#13](https://github.com/awslman/efficientvim-cifar100/pull/13)（`b5e0c30`）、[#14](https://github.com/awslman/efficientvim-cifar100/pull/14)（`a100dd0`）、[#15](https://github.com/awslman/efficientvim-cifar100/pull/15)（`8419a0d`）；文件：`README.md`、`CONTRIBUTING.md`、`docs/repo-audit.md`、`docs/spike-report.md`、`docs/topic-selection.md`、`data/README.md`、`results/environment/`、`.github/workflows/ci.yml` |
| 麦俊荣 / 202425310816 | 数据与评测 | 修复归一化统计通道 reshape bug（全 45,000 train 索引计算逐通道 mean/std）、训练/验证/测试划分与泄漏防护测试、一次性冻结 test 评估（commit 校验 + 跟踪文件干净检查 + 防重复覆盖）、误差/混淆矩阵分析脚本 | PR [#10](https://github.com/awslman/efficientvim-cifar100/pull/10)（`3ed0849`）、[#11](https://github.com/awslman/efficientvim-cifar100/pull/11)（`9437653`）、[#16](https://github.com/awslman/efficientvim-cifar100/pull/16)（`4b96587`）；文件：`src/evim/data.py`、`src/evim/evaluate.py`、`data/splits/cifar100_stats.json`、`data/splits/cifar100_seed0.json`、`scripts/analyze_errors.py`、`tests/unit/test_data.py` |
| 麦俊荣 / 202425310816 | 模型与训练 | 移植官方 EfficientViM 并做课程 CIFAR Stem 适配、实现逐模块参数等容量的 ConvMixer 消融、严格配置 schema 校验（拒绝未知键）、完整断点恢复（模型/优化器/调度器/AMP scaler/RNG）与 LayerScale/HSM-SSD 公式核对、CLI `bench` 子命令与效率口径统一 | PR [#10](https://github.com/awslman/efficientvim-cifar100/pull/10)（`3ed0849`）、[#11](https://github.com/awslman/efficientvim-cifar100/pull/11)（`9437653`）、[#13](https://github.com/awslman/efficientvim-cifar100/pull/13)（`b5e0c30`）；文件：`src/evim/models/efficientvim.py`、`src/evim/models/ablation.py`、`src/evim/models/__init__.py`、`src/evim/train.py`、`src/evim/config.py`、`src/evim/efficiency.py`、`src/evim/cli.py` |
| 麦俊荣 / 202425310816 | 实验与写作 | 6 组 × 3 种子 Track A 重训（冻结 commit `exp/v2`）、ISS-09 三模型等 lr 预算 val 探针与调参后 3 种子对照（`ddof=1` 样本标准差与配对种子差值）、全套图表自动生成、论文报告 §1–§7、分工/AI 声明、附录复现命令与答辩材料撰写、PDF/DOCX 同源导出与目视核验 | PR [#12](https://github.com/awslman/efficientvim-cifar100/pull/12)（`7d12e71`）、[#13](https://github.com/awslman/efficientvim-cifar100/pull/13)（`b5e0c30`）、[#16](https://github.com/awslman/efficientvim-cifar100/pull/16)（`4b96587`）及后续 `docs/` PR；文件：`src/evim/stats.py`、`scripts/run_lr_search.py`、`scripts/run_lr_tuned.py`、`scripts/summary.py`、`scripts/make_figures.py`、`scripts/make_architecture_fig.py`、`scripts/render_formulas.py`、`scripts/build_report.py`、`results/metrics/`、`results/tables/`、`paper/report.md`、`paper/麦俊荣 202425310816.pdf`、`slides/EfficientViM_答辩.pptx`、`docs/defense-qa.md` |

## 2. 历史提交署名与改写说明

原始本地 14 个提交曾使用占位作者 `课程小组 <group@example.com>`。经本人确认后，已通过 `git filter-branch` 将历史全部提交的作者与提交者统一改写为本人 GitHub 账号 `awslman`（邮箱 `weproliferate@163.com`），随后建立 `main` 分支并推送到 GitHub。因改写提交元数据会改变 commit SHA，v1 归档目录 `results/v1_archive/` 中 `run_meta.json` 记录的旧提交哈希属于改写前哈希，对应关系与原因已在 `results/v1_archive/README.md` 中说明；Track A v2 重训所有 run 的 `run_meta.json` 统一记录冻结标签 `exp/v2` 对应的完整 40 位 commit SHA。

## 3. 生成式 AI 使用说明（诚实申报）

- **使用的 AI 工具**：**Kimi**、**DeepSeek**（日常使用中未记录到具体子版本号，故此处不虚构精确模型版本）。
- **具体用途**（与本人实际使用一致）：
  1. **bug 排查与棘手错误修复**：包括代码缺陷定位、归一化 reshape 错误分析、断点恢复与测试失败排查、训练/评估流水线调试、环境安装排障等；
  2. **编写报告**：协助组织论文复现报告、实验分析段落、设置差异表、README 与文档初稿及语言润色；
  3. **通过问答辅助理解论文**：辅助理解 HSM-SSD、SSD/NC-SSD、LayerScale、多隐状态头融合与复杂度公式的含义与推导；
  4. **模仿老师对项目完成度进行评审**：模拟评审视角检查代码规范、实验公平性、统计口径、引文与证据链漏洞，再由本人确认后逐项制定修复计划并执行。
- **人工核验方式**：
  1. 通过单元测试、集成冒烟测试与 GitHub Actions CI（`ruff check`、`ruff format --check`、`pytest`、行覆盖率 ≥70% 门禁）验证代码与流水线；
  2. 论文所有主表、消融、效率、逐类/超类/混淆对与 lr 对照表均直接由脚本从原始 `metrics.json`、`test_metrics.json`、`confusion.npy` 计算生成，本人交叉核对原始 `test_metrics.json` 与论文表格数值一致；
  3. 逐行审查移植模型代码与张量形状（HSM-SSD 的 `BCdt` 拆分、`softmax` 维度、`hz_proj` 门控、`out_proj` 顺序与 `state_dim` 含义，并用 `scripts/verify_minimal_forward.py` 核对与官方模型 `307/307` state_dict 键一致）；
  4. 人工核对参考文献的作者、会议/年份与页码（参考官方 CVF OpenAccess、PMLR 与官方 GitHub BibTeX），并人工核对官方 LICENSE、源码 commit 与修改清单。
- AI 辅助生成或修改的代码均经过上述测试与本人审查后才提交合并；实验结果全部来自真实运行产出的原始日志与 JSON，绝无伪造实验、日志或引文。
