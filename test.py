import os
import numpy as np
from dataset import load_eurosat, stratified_split
from model import MLP

def get_confusion_matrix(y_true, y_pred, num_classes):
    """
    计算混淆矩阵
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def print_confusion_matrix(cm, classes):
    """
    格式化打印混淆矩阵
    """
    print("\nConfusion Matrix:")
    # 打印表头
    header = "    True / Pred | " + " ".join([f"{c[:4]:>5}" for c in classes])
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    # 打印每一行
    for i, cls_name in enumerate(classes):
        row_str = f"{cls_name:>15} | "
        row_str += " ".join([f"{cm[i, j]:>5}" for j in range(len(classes))])
        print(row_str)
    print("-" * len(header))

def evaluate_test_set():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    model_path = os.path.join(current_dir, "best_model.npy")
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run train.py first.")
        return

    print("Loading dataset...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    
    # 必须保证 seed 与 train.py 一致，否则测试集会被污染
    (X_train, _), _, (X_test, y_test) = stratified_split(X, y, seed=42)
    print(f"Test set size: {X_test.shape[0]}")
    
    # 采用零均值标准化 (必须与训练集保持一致)
    # 为了严谨，标准化的均值和标准差必须只从训练集中算出来
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    X_test = (X_test - mean) / (std + 1e-8)
    
    # 获取类别名称列表，按索引排序
    classes = [None] * len(label_map)
    for name, idx in label_map.items():
        classes[idx] = name

    # 加载模型权重
    print(f"Loading weights from {model_path}...")
    weights = np.load(model_path, allow_pickle=True).item()
    
    # 重新初始化模型（超参数需与训练时保持一致）
    hidden_dim = weights['W1'].shape[1]
    
    model = MLP(
        input_dim=X_test.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(classes),
        activation='tanh', # 我们已经改用 tanh
        dropout_rate=0.0
    )
    
    # 覆盖权重
    model.W1 = weights['W1']
    model.b1 = weights['b1']
    model.W2 = weights['W2']
    model.b2 = weights['b2']
    
    # 进行预测
    print("Evaluating on test set...")
    logits = model.forward(X_test)
    preds = np.argmax(logits, axis=1)
    
    # 计算准确率
    acc = np.mean(preds == y_test)
    print(f"\n=> Test Accuracy: {acc:.4f} ({np.sum(preds == y_test)}/{len(y_test)})")
    
    # 打印混淆矩阵
    cm = get_confusion_matrix(y_test, preds, num_classes=len(classes))
    print_confusion_matrix(cm, classes)

if __name__ == "__main__":
    evaluate_test_set()
