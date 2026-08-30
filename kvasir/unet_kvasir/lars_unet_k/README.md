# Kvasir-SEG 二类分割：纯 U-Net 基线

本项目用于与 DRLSE-PINN U-Net 进行公平对比。模型只使用标准 U-Net 完成二类息肉分割，不包含水平集状态、共享权重迭代头、CNN Level Set Loss 或 DRLSE PDE Loss。

## 数据集与划分

默认数据集目录：

```text
G:\segmentation_data\kvasir-seg
```

目录需要包含：

```text
kvasir-seg
├── images
│   └── *.jpg
└── masks
    └── *.jpg
```

图像与掩码通过同名文件一一配对。项目按文件名排序后使用固定随机种子 `42` 打乱，随后划分为：

```text
训练集：800 张
验证集：100 张
测试集：100 张
```

该划分逻辑与 `G:\33333\levelset_pinn_drlse` 中的 Kvasir-SEG DRLSE-PINN 实验一致，因此两组实验使用相同的训练、验证和测试样本。

类别编号：

```text
0: background
1: polyp
```

## 模型与损失

模型是带四级编码器、四级解码器和跳跃连接的标准 U-Net：

```text
RGB image
  -> encoder
  -> bottleneck
  -> decoder + skip connections
  -> 1x1 conv
  -> logits [B, 2, H, W]
```

训练目标仅包含交叉熵与 Dice 损失：

```text
L = lambda_ce * CE + lambda_dice * DiceLoss
```

测试输出 mIoU、Mean Dice 和 Recall，并导出全部 100 张测试图像的预测结果。

## 训练

默认参数与 Kvasir 的 DRLSE-PINN 对照实验保持一致：输入 `256 x 256`、批量大小 `8`、训练 `120` 轮、AdamW、学习率 `1e-3`、权重衰减 `1e-4`、基础通道数 `32`、随机种子 `42`。

```powershell
cd G:\Py_research\unetk\lars_unet_k

python train_unet.py `
  --data-dir G:\segmentation_data\kvasir-seg `
  --epochs 120 --batch-size 8 `
  --image-height 256 --image-width 256 `
  --base-channels 32 --num-workers 4 --seed 42 `
  --lambda-ce 1.0 --lambda-dice 1.0 `
  --output-dir runs/kvasir_plain_unet
```

训练输出：

```text
runs/kvasir_plain_unet/best_model.pth
runs/kvasir_plain_unet/last_model.pth
runs/kvasir_plain_unet/metrics.csv
runs/kvasir_plain_unet/training_curve.png
```

## 测试并导出全部结果图

```powershell
python test_unet.py `
  --data-dir G:\segmentation_data\kvasir-seg `
  --split test `
  --checkpoint runs/kvasir_plain_unet/best_model.pth `
  --batch-size 8 --num-workers 4 `
  --output-dir runs/kvasir_plain_unet/test_results
```

测试输出：

```text
runs/kvasir_plain_unet/test_results/test_metrics.csv
runs/kvasir_plain_unet/test_results/test_prediction_manifest.csv
runs/kvasir_plain_unet/test_results/predictions/class_ids/test
runs/kvasir_plain_unet/test_results/predictions/color_masks/test
runs/kvasir_plain_unet/test_results/predictions/overlays/test
```

## 与 DRLSE-PINN U-Net 的对比

```text
纯 U-Net：
CE + Dice

DRLSE-PINN U-Net：
CE + Dice + CNN Level Set Loss + DRLSE PDE Loss
```

两组实验应使用相同的 Kvasir-SEG 划分、输入尺寸、训练轮数、优化器和随机种子。这样，最终差异才可归因于水平集相关结构与损失项，而不是数据划分或常规训练设置的变化。
