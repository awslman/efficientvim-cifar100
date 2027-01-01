# P1（EfficientViM）本机可行性 spike 报告

> 入库说明：本文件由工作区外层 `WORKSPACE/docs/p1-spike-report.md` 原样归档复制（2027-01-01），作为立项与可行性原始记录；其中涉及当时临时排障路径的描述仅作历史复盘，当前复现请按 README 执行。


> 执行日期：2026-12-12（Asia/Shanghai）
> 机器：RTX 4060 Laptop GPU（8188 MiB 专用显存，驱动 591.86）、Windows、anaconda Python 3.13.9
> 判定规则（此前约定）：**2 小时内跑通最小前向 → P1 值得换；跑不通且不写纯 PyTorch 复现 → 留在 P4。**

## 0. 结论

**通过（GO）。** EfficientViM 官方代码在本机**不需要** `mamba-ssm` / `causal-conv1d`，也不依赖 triton 或自定义 CUDA 扩展；模型文件是纯 PyTorch（torch + timm + fvcore 仅用于 FLOPs 统计），最小前向、训练一步、多尺寸/多批量基准全部跑通，显存占用 < 200 MiB，远低于 8 GB 上限。

因此按原规则：**P1 可以换**，代价是把封面题目从项目 4 改为项目 1，并把实验矩阵改为 CIFAR-100 上的三模型对比 + HSM 消融 + 效率测量。若不愿承担换题附带的写作与时间成本，留在 P4 仍是更稳的选择——但"跑不通"这一条风险已经排除。

## 1. 环境事实（本次实测）

| 项 | 结果 |
| --- | --- |
| `git clone` GitHub | 失败（`schannel: SEC_E_NO_CREDENTIALS`）；改用 `api.github.com` 经工具代理取文件 |
| 包源 | PyPI、清华镜像、download.pytorch.org 可达，但实测带宽仅 **0.05–0.56 MB/s**，直接 pip 装 2.5 GB 的 torch 不可行 |
| torch 来源 | 本机 pip 缓存（`%LOCALAPPDATA%\pip\cache`）里已有完整 wheel：**torch 2.7.1+cu118（cp313）+ torchvision 0.22.1+cu118（cp313）**，复制后直接解压使用 |
| 运行环境 | 未污染 anaconda：torch/torchvision/timm/numpy 全部解压到 `_spike/.torch_env`，运行时 `sys.path` 前置 |
| anaconda numpy | 已损坏（`numpy/__init__.py` 为空，导入后无 `ndarray`）；改用缓存中 **numpy 2.3.2（cp313）** 解压到隔离目录 |
| fvcore | 未安装（镜像页取不到 whl）；模型文件顶层 `from fvcore.nn import flop_count` 用运行时占位模块满足，**不影响前向** |
| timm | 1.0.9（从清华镜像下载 2.2 MB wheel 后解压） |

## 2. 最小前向与基准结果

模型：`EfficientViM_M1`（官方配置：embed_dim [128,192,320]、depths [2,2,2]、state_dim [49,25,9]），`num_classes=100`。
计时：预热 10 次，测 50 次（推理）/ 30 次（训练），每次配置前 `cuda.synchronize` + 重置显存峰值统计。

| 输入 | batch | 模式 | 单步耗时 | 吞吐 | 显存峰值（alloc/reserved） |
| --- | --- | --- | --- | --- | --- |
| 224×224 | 1 | 推理 | 10.05 ms | 99.5 img/s | 34.0 / 56.0 MiB |
| 224×224 | 8 | 推理 | 9.96 ms | 803 img/s | 48.2 / 60.0 MiB |
| 96×96 | 1 | 推理 | 9.43 ms | 106 img/s | 32.5 / 34.0 MiB |
| 64×64 | 1 | 推理 | 9.51 ms | 105 img/s | 32.5 / 34.0 MiB |
| 32×32 | 1 | 推理 | 9.91 ms | 101 img/s | 32.4 / 34.0 MiB |
| 32×32 | 64 | **训练一步** | 32.75 ms | 1954 img/s | 146.3 / 176.0 MiB |
| 64×64 | 16 | **训练一步** | 32.38 ms | 494 img/s | 110.4 / 124.0 MiB |

参数量：**5.81 M**（M1，100 类）。

观察：
1. 训练一步（前向+反向+优化器）在 32×32、batch 64 下仅占约 150 MiB，**8 GB 显存绰绰有余**；CIFAR-100 全量训练完全可行。
2. batch-1 延迟在 32 与 224 之间几乎不随分辨率变化（9.9 vs 10.1 ms），说明**batch-1 延迟由固定开销（Python/内核启动）主导**。这与论文的"效率"卖点直接相关：课程实验里若做延迟表，必须按论文口径（预热 50–100 次、CUDA 同步、固定线程数）测量，并同时报告吞吐量，否则结论不可靠。

## 3. CIFAR 适配的关键发现

官方 `Stem` 是 4 段 stride-2（共 16× 下采样），对 224×224 得到 14×14 进入 stage0，之后各 stage 输入依次为 14→7→4（末级特征图 4×4；早期此处笔误多写一个 2，已在 settings-diff.md 更正）。对 32×32 的 CIFAR 输入，stem 后只剩 **2×2**，三个 stage 的分辨率退化为 2→1→1→1，虽能跑通但几乎没有空间结构，精度会明显受损。

最小改动验证：把 `Stem` 改为两段 stride-2（32→8），stage 内部分辨率恢复为 **8→4→2**，前向正常（9.23 ms、5.75 M 参数）。也就是说：**CIFAR 适配只需改 stem 加训练超参，不需要改 HSM/SSD 主体**。

## 4. 与"课程要求"的差距（改题后要补的工作）

- 改 stem（如上）与 CIFAR 训练脚本（数据增强、优化器、调度、混合精度）；
- 三模型对比（EfficientViM mini / ResNet-18 / MobileNetV3-Small）同预算三种子；
- HSM 消融（用等容量卷积替换 HSM）+ 效率测量（参数量、FLOPs、吞吐、batch-1 延迟、显存峰值）；
- 报告必须写"论文（ImageNet）设置 vs 课程（CIFAR-100 mini）设置"的对照表，不得把缩减结果等同于论文结论。

## 5. 复现命令

环境（隔离目录，不污染 anaconda）：

```powershell
# 一键从本机 pip 缓存还原 torch 2.7.1+cu118 / torchvision 0.22.1+cu118 / numpy 2.3.2 到 _spike/.torch_env
D:\anaconda3\python.exe _spike\setup_env.py
```

前向/基准：

```powershell
D:\anaconda3\python.exe _spike\forward_test.py --size 224 --batch 1
D:\anaconda3\python.exe _spike\run_matrix.py
D:\anaconda3\python.exe _spike\stem32_test.py
```

## 6. 建议

- **换 P1**：技术上已无阻塞，值这个"上限"。第一周先做"改 stem + 单模型短训"确认 CIFAR-100 收敛，再铺三模型对比；若 3 天内在 CIFAR-100 上拿不到合理精度曲线，回退 P4 也来得及。
- **留在 P4**：仍然最稳，且封面不用改。两条路的分歧点已从"能不能跑"变成"愿不愿承担换题的额外写作与调参成本"。
- 无论选哪个，**封面题目、实验矩阵、报告方法章节**三处要一起改（见 `docs/topic-selection.md` 第 4 节）。
