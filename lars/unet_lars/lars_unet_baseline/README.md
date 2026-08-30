# LaRS 5 类语义分割：纯 U-Net baseline

这个项目用于和 `levelset_pinn_drlse` 版本做对比。它只使用标准 U-Net 做语义分割，不包含水平集函数、共享权重迭代头、CNN Level Set Loss 或 DRLSE PDE Loss。

## 数据集

默认读取：

```text
G:\segmentation_data\LaRS_5class_semantic
```

要求目录结构为：

```text
LaRS_5class_semantic
├── images
│   ├── train
│   ├── val
│   └── test
├── masks
│   ├── train
│   ├── val
│   └── test
└── splits
    ├── train.txt
    ├── val.txt
    └── test.txt
```

类别设置和 DRLSE 项目一致：

```text
0: background_unknown
1: static_obstacle
2: water
3: sky
4: dynamic_obstacle
255: ignore
```

## 模型

模型是普通 U-Net：

```text
RGB image
  -> encoder
  -> bottleneck
  -> decoder + skip connections
  -> 1x1 conv
  -> logits [B, 5, H, W]
```

训练损失：

```text
L = lambda_ce * CE + lambda_dice * DiceLoss
```

评价指标：

```text
mIoU, Mean Dice, Recall
```

## 训练

```powershell
cd G:\Py_research\unet\lars_unet_baseline

python train_unet.py `
  --data-dir G:\segmentation_data\LaRS_5class_semantic `
  --epochs 60 --batch-size 8 `
  --image-height 256 --image-width 256 `
  --base-channels 32 --num-workers 4 `
  --lambda-ce 1.0 --lambda-dice 1.0 `
  --output-dir runs/lars_plain_unet
```

训练输出：

```text
runs/lars_plain_unet/best_model.pth
runs/lars_plain_unet/last_model.pth
runs/lars_plain_unet/metrics.csv
runs/lars_plain_unet/training_curve.png
```

## 测试并导出全部测试集结果图

```powershell
python test_unet.py `
  --data-dir G:\segmentation_data\LaRS_5class_semantic `
  --split test `
  --checkpoint runs/lars_plain_unet/best_model.pth `
  --batch-size 8 --num-workers 4 `
  --output-dir runs/lars_plain_unet/test_results
```

测试输出：

```text
runs/lars_plain_unet/test_results/test_metrics.csv
runs/lars_plain_unet/test_results/test_prediction_manifest.csv
runs/lars_plain_unet/test_results/predictions/class_ids/test
runs/lars_plain_unet/test_results/predictions/color_masks/test
runs/lars_plain_unet/test_results/predictions/overlays/test
```

## 与 DRLSE/Level Set Loss 版本的对比方式

建议保持相同数据集、输入尺寸、batch size、训练 epoch 和随机种子。主要比较：

```text
纯 U-Net:
CE + Dice

水平集 PINN 版本:
CE + Dice + CNN Level Set Loss + DRLSE PDE Loss
```

这样可以观察 Level Set Loss 与 DRLSE PDE 约束是否真的改善了边界、区域完整性和最终语义分割指标。
