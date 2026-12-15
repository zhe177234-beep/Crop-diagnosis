# ML 数据管线（第一阶段）

对应 `docs/model-training-plan.md` 第 1 周：先把数据治理做对，再谈训练。
本阶段只用 Python 标准库，不需要安装 PyTorch。

## 已实现

- `src/manifest.py`：10 类番茄标签与 PlantVillage 文件夹名映射、SHA-256
  清单生成、重复图片与跨集合泄漏校验、按 `plant_id`/`session_id` 分组
  的分层 train/val/test 划分（固定种子可复现）。
- `scripts/build_manifest.py`：只读扫描「每类一个文件夹」的数据集。
- `scripts/split_dataset.py`：给清单分配划分并打印每类计数。
- `configs/labels.json` / `configs/baseline.json`：标签与基线实验配置
  （MobileNetV3-Large → EfficientNetV2-S → ConvNeXt-Tiny，见规划 §5）。

## 用法

```bash
# 1) 原始图片放本地（已被 .gitignore 排除，不要提交到 Git）
python ml/scripts/build_manifest.py /path/to/PlantVillage/tomato \
  --source plantvillage --license "<下载时核实的许可>" \
  --out ml/data/plantvillage.manifest.csv

# 2) 分组划分（同一植株/拍摄批次不会跨集合）
python ml/scripts/split_dataset.py ml/data/plantvillage.manifest.csv --seed 42
```

自采田间数据在清单里补齐 `plant_id`、`session_id`、`labeler` 后再划分；
不确定样本不要进监督训练（见规划 §3.4）。

## 下一步（未实现）

去重感知哈希、训练/评测脚本（宏平均 F1、混淆矩阵、校准与拒识）、
ONNX 导出与 FastAPI 集成，按规划 §5.3 的 E0→E6 顺序推进。

## 训练与评测（第二阶段）

训练依赖与 Web 应用分离，先按本机 CUDA/CPU 环境安装 PyTorch，再安装：

```bash
pip install -r ml/requirements-ml.txt
```

训练基线模型（清单必须已经包含 train/val/test 划分）：

```bash
python ml/scripts/train.py \
  --manifest ml/data/plantvillage.split.csv \
  --image-root /path/to/PlantVillage/tomato \
  --config ml/configs/baseline.json \
  --out ml/reports/E0
```

评测并生成 `report.json`、`report.md`、`predictions.csv`：

```bash
python ml/scripts/evaluate.py \
  --checkpoint ml/reports/E0/best.pt \
  --manifest ml/data/plantvillage.split.csv \
  --image-root /path/to/PlantVillage/tomato \
  --split test \
  --out ml/reports/E0/test
```

导出 ONNX：

```bash
python ml/scripts/export_onnx.py \
  --checkpoint ml/reports/E0/best.pt \
  --out ml/reports/E0/model.onnx
```

评测报告包含准确率、宏平均 F1、每类 Precision/Recall/F1、混淆矩阵、
Top-3 准确率、ECE 校准误差、未知拒识覆盖率与接受样本准确率。
