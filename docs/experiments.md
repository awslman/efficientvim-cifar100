# 实验记录

> 每次运行追加一行；主表由 scripts/make_tables.py 生成，禁止手抄。

## 运行记录

| 日期 | 实验 | 模型 | 种子 | commit | 命令 | 结果文件 | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-12 | 全部 18 run（串行） | 6 组配置 × 3 种子 | 0/1/2 | 见 run_meta | `powershell -File scripts/train_all.ps1` | `results/raw/*/seed*/` | 前台窗口 `train_all.ps1`，日志 `results/run_all.log` |

## 测试集封存

- 测试集只在最终配置上评估一次；`evaluate.py` 要求 `--frozen-commit` 与当前 HEAD 一致。
- 每次测试评估前在此登记 commit 与时间。
