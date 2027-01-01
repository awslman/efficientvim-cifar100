> 注：由脚本读取三种子 per_class_acc 均值生成（%）；与 confusion 行比例一致（每类 100 图）。

## 各模型最高 / 最低 Top-5 类别

| 模型 | 均值最高 5 类 | 均值最低 5 类 | 说明 |
| --- | --- | --- | --- |
| ResNet-18 | motorcycle (95.7%), orange (94.0%), road (93.0%), wardrobe (93.0%), skunk (92.7%) | seal (49.0%), boy (49.7%), man (54.7%), bowl (55.7%), possum (55.7%) | 三种子均值排序 |
| ResNet-18 w0.65 | motorcycle (94.3%), wardrobe (94.0%), road (93.3%), sunflower (91.0%), orange (91.0%) | otter (43.3%), seal (45.3%), bowl (49.0%), boy (52.3%), mouse (52.7%) | 三种子均值排序 |
| EfficientViM-M1 | orange (88.3%), road (88.0%), apple (87.3%), wardrobe (87.3%), skunk (87.0%) | otter (21.3%), seal (25.7%), woman (31.7%), bear (32.0%), girl (33.3%) | 三种子均值排序 |
| EfficientViM (ConvMixer) | wardrobe (90.7%), motorcycle (89.3%), road (89.0%), skunk (87.0%), orange (87.0%) | seal (25.7%), otter (26.3%), bowl (34.0%), squirrel (35.7%), lizard (35.7%) | 三种子均值排序 |
| MobileNetV3-S | wardrobe (82.3%), plain (82.3%), road (81.7%), sunflower (80.3%), skyscraper (78.7%) | seal (17.3%), otter (19.3%), possum (21.0%), bowl (23.7%), man (24.0%) | 三种子均值排序 |
| MobileNetV3-L | wardrobe (87.0%), road (86.3%), orange (85.3%), plain (85.0%), motorcycle (84.3%) | seal (23.3%), otter (25.3%), bowl (28.0%), man (29.7%), possum (29.7%) | 三种子均值排序 |

## 代表性类别跨模型准确率对照（脚本实测）

| 类别 | ResNet-18 | ResNet-18 w0.65 | EfficientViM-M1 | EfficientViM (ConvMixer) | MobileNetV3-S | MobileNetV3-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| road | 93.0% | 93.3% | 88.0% | 89.0% | 81.7% | 86.3% |
| wardrobe | 93.0% | 94.0% | 87.3% | 90.7% | 82.3% | 87.0% |
| orange | 94.0% | 91.0% | 88.3% | 87.0% | 77.0% | 85.3% |
| motorcycle | 95.7% | 94.3% | 86.7% | 89.3% | 78.3% | 84.3% |
| skunk | 92.7% | 90.7% | 87.0% | 87.0% | 73.3% | 79.7% |
| sunflower | 91.7% | 91.0% | 85.3% | 85.7% | 80.3% | 82.7% |
| seal | 49.0% | 45.3% | 25.7% | 25.7% | 17.3% | 23.3% |
| otter | 56.3% | 43.3% | 21.3% | 26.3% | 19.3% | 25.3% |
| possum | 55.7% | 55.0% | 34.7% | 36.3% | 21.0% | 29.7% |
| woman | 60.7% | 60.7% | 31.7% | 36.3% | 26.0% | 31.0% |
| man | 54.7% | 54.7% | 36.3% | 36.0% | 24.0% | 29.7% |
| bear | 62.0% | 53.7% | 32.0% | 36.0% | 25.7% | 34.3% |
| lizard | 59.7% | 54.3% | 34.3% | 35.7% | 25.3% | 33.0% |
| girl | 56.3% | 52.7% | 33.3% | 37.7% | 31.3% | 38.7% |
| boy | 49.7% | 52.3% | 35.0% | 41.7% | 31.3% | 35.7% |
