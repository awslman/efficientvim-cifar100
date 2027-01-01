# 贡献指南（CONTRIBUTING）

本仓库是《深度学习》课程项目仓库（单人小组，但按团队工程规范执行 Issue → 分支 → PR → CI → Squash merge 流程）。所有后续改动必须走 Pull Request 合入 `main`，禁止直接向 `main` 推送绕过 CI。

## 1. Issue 与分支命名

- 先开 GitHub Issue 说明背景、目标、验收条件与负责人。
- 从最新 `main` 切短生命周期分支：
  - `feature/<topic>`：新功能（如新增模型或指标）
  - `fix/<topic>`：缺陷修复（如归一化、配置校验）
  - `docs/<topic>`：论文、README、审计与答辩文档
  - `chore/<topic>`：依赖、CI、脚本与工程配置
  - `experiment/<topic>`：实验协议与复现配置（不直接改主表数值文件）

## 2. 提交信息格式（Conventional Commits）

采用 `type(scope): summary` 格式，**summary 使用英文**、简明描述动机与改动：

- 常用 `type`：`feat`、`fix`、`test`、`docs`、`chore`、`refactor`（`refactor` 亦可写成 `chore`/`feat` 对应模块）。
- 示例：
  - `fix(data): repair RGB normalization stats and equal-capacity ablation`
  - `feat(train): strict config schema, full checkpoint resume and frozen eval guards`
  - `docs(audit,data): pin official commit and MIT license`

每个提交作者必须是真实身份（`git config user.name` / `user.email`），不得使用 `group@example.com` 占位作者。

## 3. 代码规范与工具统一说明

- **统一使用 Ruff**：本项目只用 Ruff（`pyproject.toml` 配置 `select = ["E", "F", "W", "I", "UP", "B"]`）同时承担 lint 与格式化，**不再混用 black / isort / flake8**。原因：Ruff 内置了 flake8 规则集（`E`/`F`/`W`）、isort 导入排序（`I`）和 black 兼容格式化器，三套工具混用容易产生行宽冲突与重复检查；单一工具由 `pyproject.toml` 一处配置即可保证 CI 与本地完全一致。
- **行宽 `line-length = 79`**：课程两份规范分别提到 88（工程规范 PDF）与 79/72（附件 2）。本项目统一按更严格的 **79 列**配置，因此代码天然同时满足 79 列与 88 列两档要求；中英文混合行按 Ruff 显示宽度计列。
- `src/evim/` 下公共函数、类与关键方法须具备完整参数/返回值类型标注与 Google 风格 docstring（说明张量形状与 `Args/Returns/Raises`）。
- 不提交任何个人绝对路径（如 `C:\Users\...`、`D:\...`）、不修改 `sys.path`、不依赖外部目录环境。

## 4. 提交前本地门禁（必须全部通过）

在项目根目录、激活项目 `.venv` 且不设置外部 `PYTHONPATH` 的情况下执行：

```bash
ruff check .
ruff format --check .
pytest -q
pytest --cov=evim --cov-report=term-missing --cov-fail-under=70
python scripts/reproduce.py --mode smoke
```

任一命令非零退出都不得发起 PR。若新增了依赖，须同步更新 `pyproject.toml` 与 `requirements-lock.txt`（禁止把个人整个 conda 环境无筛选 `pip freeze` 进锁文件）。

## 5. PR 与合并流程

1. 推送分支到 GitHub，按 `.github/PULL_REQUEST_TEMPLATE.md` 填写变更内容、`Closes #<issue>`、验证复选框、对实验结果的影响及无密钥/大文件检查。
2. GitHub Actions `lint-test`（Ruff check + format check + pytest + 70% 覆盖率门禁）必须为绿色；CI 失败先修复到绿，绝不合并红 CI。
3. 采用 **Squash and merge** 合入 `main`（保持 `main` 线性历史与清晰主题），合并后立即删除远程与本地分支并 `git pull --ff-only origin main` 同步本地。
4. 涉及实验主结果的改动须满足实验纪律：测试集只在冻结 commit（tag 如 `exp/v2`）后对 `best.pt` 一次性评估；新训练写入隔离目录，不覆盖历史原始结果。

## 6. 标签冻结

最终定稿在 `main` 最新绿色提交上打注释标签 `v1.0.0`（`git tag -a v1.0.0 -m "course final release"`）并推送远端；Track A 重训与冻结评估对应的代码/配置版本另以 `exp/v2` 标签固定，论文附录与 `run_meta.json` 可追溯核对。
