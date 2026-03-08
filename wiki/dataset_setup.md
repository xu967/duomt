# 数据集路径配置说明

## FLIR-align-3class（RGB + 红外，3 类）

- **数据位置**：`MutilModel_3871538535/FLIR-align-3class/FLIR-align-3class`（项目内数据集根，visible/infrared/labels 在此目录下）
- **结构**：`visible/train|test`、`infrared/train|test`、`labels/train|test`

### 配置文件

- 多模态训练用配置：`ultralytics/cfg/datasets/mmdata/flir_align_3class.yaml`
- 项目根目录副本（便于传参）：`data_flir_align_3class.yaml`

训练时指定数据示例：

```bash
# 使用项目根目录的 yaml
data=data_flir_align_3class.yaml

# 或使用 cfg 下完整路径
data=ultralytics/cfg/datasets/mmdata/flir_align_3class.yaml
```

### 首次使用：创建目录联结

代码通过路径中的 `images` → `labels` 查找标签，且多模态需要 `images`（RGB）和 `images_ir`（红外）。  
FLIR 原始目录为 `visible`、`infrared`，因此需在**数据集根目录**下建立联结（不复制数据）：

1. **以管理员身份**打开 CMD，执行（可修改为你的实际路径）：

   ```bat
   "D:\26_3_2\MutilModel-3871538535\MutilModel_3871538535\ultralytics\cfg\datasets\scripts\link_flir_for_mm.bat"
   ```

   或带参数指定数据集根目录：

   ```bat
   link_flir_for_mm.bat "D:\26_3_2\MutilModel-3871538535\MutilModel_3871538535\FLIR-align-3class\FLIR-align-3class"
   ```

2. 脚本会在数据集根下创建：
   - `images` → `visible`
   - `images_ir` → `infrared`

完成后即可用上述 `data=...yaml` 进行多模态训练。
