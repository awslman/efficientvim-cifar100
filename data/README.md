# CIFAR-100 数据说明与使用规范

## 基本信息
- **数据集名称**：CIFAR-100（Python 版本压缩包 `cifar-100-python.tar.gz`）。
- **作者 / 机构**：Alex Krizhevsky（University of Toronto，2009 技术报告
  *Learning Multiple Layers of Features from Tiny Images*）。
- **官方页面**：https://www.cs.toronto.edu/~kriz/cifar.html
- **官方下载 URL**：https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
- **样本规模**：官方训练集 **50,000** 张（100 个 fine 类，每类 **500** 张训练图；
  另映射到 20 个 coarse 超类，每个超类 5 个细类）；官方测试集 **10,000** 张
  （每类 100 张）。图像为 32×32 RGB（像素矩阵在 pickle 中以 `(N, 3072)` 存储，
  列顺序为 1024 个 R、1024 个 G、1024 个 B）。

## 完整性实测（2027-01-01 在本机重新计算）
| 字段 | 实测值 |
| --- | --- |
| 文件大小 | 169,001,437 字节（约 161.2 MiB） |
| MD5 | `eb9058c3a382ffc7106e4002c42a8d85`（与官方公布值一致） |
| SHA256 | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` |
| 本机文件修改时间 | 2026-12-12 19:40（首次获取窗口为 2026-12-07 至 2026-12-12） |

## 获取与校验
```bash
python scripts/download_data.py --root data/raw
# 只校验本地压缩包（不下载）：
python scripts/download_data.py --check-only
```
`download_url` 下载完成后自动校验 MD5；脚本同时打印 SHA256 供二次核对。
本仓库**不存储、不再分发原始图片或压缩包**（`data/raw/`、`data/cifar-100-python/`
均在 `.gitignore` 中忽略），Git 仓库只保存划分索引、统计量 JSON 与本说明。
临时写入测试文件 `data/raw/_writetest.txt` 已清理且不入库。

## 目录与读取方式
- 训练代码优先通过 `evim.cifar_tar.CIFAR100Tar` 直接从
  `data/raw/cifar-100-python.tar.gz` 读入内存（绕过 Windows 解压权限问题），
  也兼容 torchvision 解压后的目录。
- 划分 JSON：`data/splits/cifar100_seed0.json`（已纳入 Git 跟踪）。

## 固定划分规则与防泄漏纪律
1. 在官方 50,000 训练样本上用 `random.Random(0)` 洗牌索引，取前 5,000（10%）
   作为验证集 `val`，其余 **45,000** 作为训练集 `train`；`train` 与 `val`
   索引交集为空，`val` 覆盖全部 100 个类别。
2. 官方 **10,000 测试样本**保持原样作为 `test`（划分 JSON 中的 `test` 字段为
   `0..9999` 的官方测试集内索引，与 `train`/`val` 的官方训练集内索引属于不同
   数组空间）。测试集不参与任何训练、早停、学习率选择或归一化估计。
3. **归一化统计量只在全部 45,000 个 `train_indices` 上拟合**：还原为
   `(N, 3, 32, 32)` 后按通道计算 R/G/B 均值与标准差，当前文件
   `data/splits/cifar100_stats.json` 数值为：
   - `mean = [0.50746, 0.48698, 0.44109]`
   - `std  = [0.26729, 0.25639, 0.27620]`（像素总体标准差，ddof=0）
   - `num_samples = 45000`，`split_seed = 0`。
   生成命令：`python scripts/make_splits.py --seed 0`。

## 许可证与使用条款
CIFAR-100 由多伦多大学公开发布供学术研究与非商业科研基准使用（具体条款见
官方页面及 *80 Million Tiny Images* 数据集说明）。原始图像采集自网络
（80M Tiny Images），本项目仅将其作为课程学术基准，在报告中讨论其类别
场景偏置与标签主观性，不对原始图像主张版权。
