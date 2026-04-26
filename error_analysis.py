import os
import numpy as np
import matplotlib.pyplot as plt
from dataset import load_eurosat, stratified_split
from model import MLP

def run_error_analysis(num_samples=5):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    model_path = os.path.join(current_dir, "best_model.npy")
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please train a model first.")
        return

    print("Loading dataset...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    (X_train, _), _, (X_test, y_test) = stratified_split(X, y, seed=42)
    
    # 采用零均值标准化，计算均值和方差用于归一化测试集
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    X_test_norm = (X_test - mean) / (std + 1e-8)
    
    # 获取类别名称列表，按索引排序
    classes = [None] * len(label_map)
    for name, idx in label_map.items():
        classes[idx] = name

    # 加载模型权重
    weights = np.load(model_path, allow_pickle=True).item()
    hidden_dim = weights['W1'].shape[1]
    
    model = MLP(
        input_dim=X_test.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(classes),
        activation='tanh',
        dropout_rate=0.0
    )
    model.W1 = weights['W1']
    model.b1 = weights['b1']
    model.W2 = weights['W2']
    model.b2 = weights['b2']
    
    # 预测测试集 (注意传入的是归一化后的数据)
    logits = model.forward(X_test_norm)
    preds = np.argmax(logits, axis=1)
    
    # 找出分类错误的索引
    error_indices = np.where(preds != y_test)[0]
    print(f"Found {len(error_indices)} errors out of {len(y_test)} test samples.")
    
    # 尝试寻找 "Highway" 预测成 "River" 或反过来的典型错例
    # Highway 的 index
    idx_highway = label_map.get('Highway', -1)
    idx_river = label_map.get('River', -1)
    
    typical_errors = []
    for i in error_indices:
        true_l = y_test[i]
        pred_l = preds[i]
        # 挑选典型错误：高速公路和河流互相混淆的
        if (true_l == idx_highway and pred_l == idx_river) or (true_l == idx_river and pred_l == idx_highway):
            typical_errors.append(i)
            
    # 如果典型错误不够，就用其它错误凑数
    np.random.seed(42)
    np.random.shuffle(error_indices)
    
    selected_indices = typical_errors[:num_samples]
    if len(selected_indices) < num_samples:
        for i in error_indices:
            if i not in selected_indices:
                selected_indices.append(i)
            if len(selected_indices) == num_samples:
                break
                
    # 绘图
    fig, axes = plt.subplots(1, num_samples, figsize=(3 * num_samples, 4))
    if num_samples == 1:
        axes = [axes]
        
    for ax, i in zip(axes, selected_indices):
        true_label = classes[y_test[i]]
        pred_label = classes[preds[i]]
        
        # 恢复图像形状并反归一化 (从 0~1 变回 0~255)
        img = X_test[i].reshape((64, 64, 3))
        img = np.clip(img, 0, 1)  # 确保在合法范围
        
        ax.imshow(img)
        ax.set_title(f"True: {true_label}\nPred: {pred_label}", color='red')
        ax.axis('off')
        
    plt.suptitle("Error Analysis: Misclassified Samples", fontsize=16)
    out_path = os.path.join(current_dir, "error_analysis.png")
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    print(f"Error analysis plot saved to {out_path}")

if __name__ == "__main__":
    run_error_analysis(num_samples=5)
