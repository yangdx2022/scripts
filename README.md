# EuroSAT 地表覆盖分类 (纯 NumPy 实现)

本项目包含一个纯 NumPy 实现的 3 层多层感知机 (MLP)，用于 EuroSAT\_RGB 数据集的地表覆盖分类。
本项目完全从零开始构建，**没有**使用 PyTorch、TensorFlow 或 JAX 等带有自动微分功能的深度学习框架。

## 实现的核心功能

- **数据加载与分层划分**：解析原始图像文件夹，缓存为 `.npz` 加快后续读取速度。实现了 8:1:1 的分层划分 (Stratified Split)，保证了 10 个类别在训练、验证、测试集中的比例一致。
- **自定义 MLP 与反向传播**：完全手写前向传播、交叉熵损失计算以及反向传播的解析梯度推导。
- **工业级优化策略**：
  - `He` 与 `Xavier` 权重初始化。
  - `L2` 正则化 (Weight Decay)。
  - **零均值标准化 (Zero-mean Standardization)**，缓解梯度消失。
  - 带有**动量 (Momentum)** 的 Mini-batch SGD。
  - 支持 **Warmup + 余弦退火 (Cosine Annealing)** 的学习率调度。
- **网格搜索调参**：提供两套自动化网格搜索脚本（基础版与高级优化版），并带有防止中断的 CSV 边跑边存机制。
- **评估与可视化**：
  - 测试集 Accuracy 评估与 Confusion Matrix (混淆矩阵) 生成。
  - 隐藏层权重的空间模式可视化。
  - 分类错误样本的错例对比图生成（用于 Error Analysis）。

## 目录结构

- `dataset.py`: 图像加载、预处理、缓存、分层划分与 mini-batch 生成器。
- `model.py`: `MLP` 类的核心实现，包含 `forward()`, `compute_loss()`, `backward()`, 与带 Momentum 的 `step()`。
- `train.py`: 核心训练循环，使用最佳网格搜索参数（lr=0.01, hidden\_dim=256, epoch=50）进行训练，保存 `best_model.npy`。
- `test.py`: 加载最佳权重，在独立测试集上评估并打印混淆矩阵。
- `hyperparam_search_baseline.py`: 最初的、未加高级优化的基础网格搜索脚本。
- `hyperparam_search_advanced.py`: 基于标准化与动量等高级优化的网格搜索脚本。
- `visualize.py`: 第一层权重的空间模式可视化，生成 `weight_visualization.png`。
- `error_analysis.py`: 挑选并绘制错分样本，生成 `error_analysis.png`。
- `Report.md`: 最终实验报告大纲。

## 运行指南

1. **环境依赖**:
   ```bash
   pip install numpy matplotlib pillow
   ```
2. **准备数据集**:
   请确保将下载解压好的 `EuroSAT_RGB` 文件夹放在本项目根目录下。
3. **直接训练 (基于已找到的最优参数)**:
   ```bash
   python train.py
   ```
4. **复现网格搜索 (可选)**:
   ```bash
   # 跑基础版搜索
   python hyperparam_search_baseline.py
   # 跑高级版搜索
   python hyperparam_search_advanced.py
   ```
5. **测试与可视化**:
   必须在训练完毕，且当前目录存在 `best_model.npy` 时运行：
   ```bash
   python test.py
   python visualize.py
   python error_analysis.py
   ```

