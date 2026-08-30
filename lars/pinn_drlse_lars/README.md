# LaRS 5类语义分割：CNN Level Set Loss + DRLSE PDE 约束

## 1. 数据集类别

```text
0: background_unknown
1: static_obstacle
2: water
3: sky
4: dynamic_obstacle
255: ignore
```

当前划分：

```text
train: 2242 张
val:    280 张
test:   281 张
```

## 2. 损失函数

总损失为：

```text
L = lambda_ce * L_ce
  + lambda_dice * L_dice
  + lambda_ls * L_levelset
  + lambda_pde * L_drlse_pde
```

其中 `L_levelset` 来自论文 **CNN-based Semantic Segmentation using Level Set Loss**。实现步骤：

```text
P_l = softmax(phi_final * logit_scale) 的第 l 类概率图
varphi_l = P_l - 0.5
H_epsilon*(varphi_l) = 0.5 * (1 + tanh(varphi_l / epsilon))
```

然后对每个类别的二值 ground truth `G_l` 计算区域型水平集能量：

```text
E_ls = sum_l [
  integral |G_l - c_l,1|^2 H_epsilon*(varphi_l)
  + integral |G_l - c_l,2|^2 (1 - H_epsilon*(varphi_l))
]
```

`L_drlse_pde` 为 DRLSE 残差形式：

```text
R_k = (phi_{k+1} - phi_k) / dt - DRLSE_rhs(phi_k, image)
L_pde = mean(R_k^2)
```


## 3. 主实验训练

```powershell
python train_semantic_pinn_levelset.py --data-dir G:\segmentation_data\LaRS_5class_semantic --epochs 60 --batch-size 8 --image-height 256 --image-width 256 --base-channels 32 --num-steps 5 --refinement-step-size 1.0 --num-workers 4 --lambda-ce 1.0 --lambda-dice 1.0 --lambda-ls 0.2 --lambda-pde 0.1 --level-set-epsilon 0.05 --drlse-mu 0.2 --drlse-lambda-edge 1.0 --drlse-epsilon 1.5 --edge-sigma 1.0 --output-dir runs/lars_drlse_levelset_loss
```

## 4. 验证集评估

```powershell
python evaluate.py --data-dir G:\segmentation_data\LaRS_5class_semantic --split val --checkpoint runs/lars_drlse_levelset_loss/best_model.pth --batch-size 8 --num-workers 4 --output runs/lars_drlse_levelset_loss/val_metrics.csv
```

## 5. 测试集评估与全部图片导出

```powershell
python test_semantic_pinn_levelset.py --data-dir G:\segmentation_data\LaRS_5class_semantic --split test --checkpoint runs/lars_drlse_levelset_loss/best_model.pth --batch-size 8 --num-workers 4 --output-dir runs/lars_drlse_levelset_loss/test_results
```

输出包括：

```text
runs/lars_drlse_levelset_loss/test_results/test_metrics.csv
runs/lars_drlse_levelset_loss/test_results/test_prediction_manifest.csv
runs/lars_drlse_levelset_loss/test_results/predictions/class_ids/test/*_pred_classIds.png
runs/lars_drlse_levelset_loss/test_results/predictions/color_masks/test/*_pred_color.png
runs/lars_drlse_levelset_loss/test_results/predictions/overlays/test/*_pred_overlay.png
```

评估指标：

```text
mIoU
Mean Dice
Recall
```

## 7. 消融实验

```powershell
python run_ablation.py --data-dir G:\segmentation_data\LaRS_5class_semantic --epochs 60 --batch-size 8 --image-height 256 --image-width 256 --base-channels 32 --num-steps 5 --num-workers 4 --output-dir runs/lars_drlse_levelset_loss_ablation
```
