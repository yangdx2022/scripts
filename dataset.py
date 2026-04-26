import os
import glob
import numpy as np
from PIL import Image

def load_eurosat(data_dir, img_size=(64, 64), cache_path="eurosat_data.npz"):
    """
    遍历目录读取所有类别的图像，将其转换为 NumPy 数组。
    为了加快后续调试的加载速度，第一次读取后会缓存为 .npz 文件。
    
    返回:
        X: np.ndarray, shape=(N, img_size[0]*img_size[1]*3)
        y: np.ndarray, shape=(N,)
        label_to_idx: dict, 类别名到索引的映射
    """
    if os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}...")
        data = np.load(cache_path, allow_pickle=True)
        return data['X'], data['y'], data['label_to_idx'].item()

    print(f"Parsing images from {data_dir}... this may take a moment.")
    X, y = [], []
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    label_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    
    for cls_name in classes:
        cls_dir = os.path.join(data_dir, cls_name)
        img_paths = glob.glob(os.path.join(cls_dir, "*.jpg"))
        for path in img_paths:
            try:
                img = Image.open(path).convert('RGB')
                if img.size != img_size:
                    img = img.resize(img_size)
                # 归一化到 [0, 1] 范围，并展平为一维特征向量
                img_arr = np.array(img, dtype=np.float32) / 255.0
                X.append(img_arr.flatten())
                y.append(label_to_idx[cls_name])
            except Exception as e:
                print(f"Error loading {path}: {e}")
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    # 保存缓存
    print(f"Saving cached data to {cache_path}...")
    np.savez_compressed(cache_path, X=X, y=y, label_to_idx=label_to_idx)
    
    return X, y, label_to_idx

def stratified_split(X, y, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    分层划分数据集为训练集、验证集和测试集，保证每个类别在各集合中的比例一致。
    """
    np.random.seed(seed)
    num_classes = len(np.unique(y))
    
    train_idx, val_idx, test_idx = [], [], []
    
    for c in range(num_classes):
        c_idx = np.where(y == c)[0]
        np.random.shuffle(c_idx)
        
        n = len(c_idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_idx.extend(c_idx[:n_train])
        val_idx.extend(c_idx[n_train:n_train+n_val])
        test_idx.extend(c_idx[n_train+n_val:])
        
    # 打乱最终的集合，防止类别扎堆
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)
    
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])

def get_batches(X, y, batch_size, shuffle=True):
    """
    生成 mini-batch 数据的生成器
    """
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)
    
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]

if __name__ == "__main__":
    # 测试和验证数据加载代码
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    
    print("="*40)
    print("1. Loading dataset...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    print(f"Total samples: {X.shape[0]}, Feature dim: {X.shape[1]}")
    print(f"Classes map: {label_map}")
    
    print("\n" + "="*40)
    print("2. Splitting dataset (Train 80%, Val 10%, Test 10%)...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y)
    print(f"Train set: X={X_train.shape}, y={y_train.shape}")
    print(f"Val set:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test set:  X={X_test.shape}, y={y_test.shape}")
    
    print("\n" + "="*40)
    print("3. Testing batch generator...")
    for batch_X, batch_y in get_batches(X_train, y_train, batch_size=64):
        print(f"First batch shape: X={batch_X.shape}, y={batch_y.shape}")
        break
    print("Dataset module is ready!")
