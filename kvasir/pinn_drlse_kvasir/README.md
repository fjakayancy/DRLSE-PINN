# Kvasir-SEG 二分类息肉分割：CNN Level Set Loss + DRLSE PDE 约束

本项目由原来的 LaRS 五分类语义分割版本改成 Kvasir-SEG 二分类医学图像分割版本。任务是给定一张内镜图像，预测息肉区域的二值分割 mask。

## 1. 数据集结构

默认数据集路径：

```text
G:\segmentation_data\kvasir-seg
```

要求目录结构：

```text
kvasir-seg
  images
    *.jpg
  masks
    *.jpg
```

类别定义：

```text
0: background
1: polyp
255: ignore
```

Kvasir-SEG 共 1000 张图像。本项目默认按固定 seed=42 自动划分：

```text
train: 800 张
val:   100 张
test:  100 张
```

如果想把划分文件显式写出来，可以运行：

```powershell
python make_kvasir_train_val_test_split.py --data-dir "G:\segmentation_data\kvasir-seg"
```

会生成：

```text
G:\segmentation_data\kvasir-seg\splits\train.txt
G:\segmentation_data\kvasir-seg\splits\val.txt
G:\segmentation_data\kvasir-seg\splits\test.txt
```

## 2. 损失函数

总损失为：

```text
L = lambda_ce * L_ce
  + lambda_dice * L_dice
  + lambda_ls * L_levelset
  + lambda_pde * L_drlse_pde
```

其中：

```text
L_ce:        像素级交叉熵损失
L_dice:      Dice 损失，缓解前景/背景面积不平衡
L_levelset:  CNN Level Set Loss，鼓励预测区域满足区域一致性
L_drlse_pde: DRLSE 演化方程残差，是本项目体现 PINN 思想的核心项
```

DRLSE PDE 残差形式为：

```text
R_k = (phi_{k+1} - phi_k) / dt - DRLSE_rhs(phi_k, image)
L_pde = mean(R_k^2)
```

也就是让网络预测出来的水平集状态变化，尽量符合 DRLSE 给出的几何演化规律。

## 3. 检查数据集

```powershell
cd G:\33333\levelset_pinn_drlse

python download_data.py --data-dir "G:\segmentation_data\kvasir-seg"
```

预览样本：

```powershell
python inspect_dataset.py --data-dir "G:\segmentation_data\kvasir-seg" --split train --output runs/kvasir_samples.png
```

## 4. 主实验训练

```powershell
python train_semantic_pinn_levelset.py `
  --data-dir "G:\segmentation_data\kvasir-seg" `
  --epochs 60 `
  --batch-size 8 `
  --image-height 256 `
  --image-width 256 `
  --base-channels 32 `
  --num-steps 5 `
  --refinement-step-size 1.0 `
  --num-workers 4 `
  --lambda-ce 1.0 `
  --lambda-dice 1.0 `
  --lambda-ls 0.2 `
  --lambda-pde 0.1 `
  --level-set-epsilon 0.05 `
  --drlse-mu 0.2 `
  --drlse-lambda-edge 1.0 `
  --drlse-epsilon 1.5 `
  --edge-sigma 1.0 `
  --output-dir runs/kvasir_drlse_levelset_loss
```

## 5. 验证集评估

```powershell
python evaluate.py `
  --data-dir "G:\segmentation_data\kvasir-seg" `
  --split val `
  --checkpoint runs/kvasir_drlse_levelset_loss/best_model.pth `
  --batch-size 8 `
  --num-workers 4 `
  --output runs/kvasir_drlse_levelset_loss/val_metrics.csv
```

## 6. 测试集评估与全部图片导出

```powershell
python test_semantic_pinn_levelset.py `
  --data-dir "G:\segmentation_data\kvasir-seg" `
  --split test `
  --checkpoint runs/kvasir_drlse_levelset_loss/best_model.pth `
  --batch-size 8 `
  --num-workers 4 `
  --output-dir runs/kvasir_drlse_levelset_loss/test_results
```

输出包括：

```text
runs/kvasir_drlse_levelset_loss/test_results/test_metrics.csv
runs/kvasir_drlse_levelset_loss/test_results/test_prediction_manifest.csv
runs/kvasir_drlse_levelset_loss/test_results/predictions/class_ids/test/*_pred_classIds.png
runs/kvasir_drlse_levelset_loss/test_results/predictions/color_masks/test/*_pred_color.png
runs/kvasir_drlse_levelset_loss/test_results/predictions/overlays/test/*_pred_overlay.png
```

评估指标：

```text
mIoU
Mean Dice
Recall
```

## 7. 消融实验

```powershell
python run_ablation.py `
  --data-dir "G:\segmentation_data\kvasir-seg" `
  --epochs 60 `
  --batch-size 8 `
  --image-height 256 `
  --image-width 256 `
  --base-channels 32 `
  --num-steps 5 `
  --num-workers 4 `
  --output-dir runs/kvasir_drlse_levelset_loss_ablation
```

默认消融项：

```text
baseline_ce_dice: CE + Dice
ce_dice_ls:       CE + Dice + CNN Level Set Loss
drlse_pde_only:   CE + Dice + DRLSE PDE Loss
ls_drlse_full:    CE + Dice + CNN Level Set Loss + DRLSE PDE Loss
```
