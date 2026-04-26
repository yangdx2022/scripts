import os
import numpy as np
import matplotlib.pyplot as plt

def visualize_weights(model_path="best_model.npy", output_path="weight_visualization.png", num_to_show=16, img_size=(64, 64, 3)):
    """
    可视化第一层隐藏层权重的空间模式。
    将权重 (12288, hidden_dim) 重塑为 (hidden_dim, 64, 64, 3) 对应的图像块。
    """
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please train a model first.")
        return
    
    print(f"Loading weights from {model_path}...")
    weights = np.load(model_path, allow_pickle=True).item()
    W1 = weights['W1']  # shape: (input_dim, hidden_dim)
    
    hidden_dim = W1.shape[1]
    print(f"W1 shape: {W1.shape}, hidden_dim: {hidden_dim}")
    
    # 随机选择若干个神经元进行展示
    np.random.seed(42)
    selected_neurons = np.random.choice(hidden_dim, num_to_show, replace=False)
    
    # 创建子图网格
    # 假设展示 16 个，则排成 4x4
    grid_size = int(np.ceil(np.sqrt(num_to_show)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    
    for i, ax in enumerate(axes.flat):
        if i < num_to_show:
            neuron_idx = selected_neurons[i]
            
            # 取出对应的权重列
            w = W1[:, neuron_idx]
            
            # 缩放到 [0, 1] 范围内，便于显示为 RGB 图像
            w_min, w_max = np.min(w), np.max(w)
            # 防止除以零
            if w_max - w_min > 1e-8:
                w_norm = (w - w_min) / (w_max - w_min)
            else:
                w_norm = w - w_min
                
            # 变形回图像的原始尺寸 (64, 64, 3)
            img = w_norm.reshape(img_size)
            
            ax.imshow(img)
            ax.set_title(f"Neuron {neuron_idx}")
        
        # 关掉坐标轴刻度
        ax.axis('off')
        
    plt.suptitle("Visualization of 1st Hidden Layer Weights", fontsize=16)
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    visualize_weights()
