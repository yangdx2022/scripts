import os
import numpy as np
import time
import csv
import itertools
from dataset import load_eurosat, stratified_split
from train import train_model

def run_grid_search():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    
    print("Loading dataset for hyperparameter search...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y, seed=42)
    
    # 采用零均值标准化 (方案A的基础)
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    X_train = (X_train - mean) / (std + 1e-8)
    X_val = (X_val - mean) / (std + 1e-8)
    
    # 搜索空间定义 (基于高级优化基线重新搜索)
    param_grid = {
        'learning_rate': [0.1, 0.05, 0.01],
        'weight_decay': [1e-5, 1e-4, 1e-3, 0.01],
        'hidden_dim': [256, 512],
        'activation': ['tanh'] # tanh 已经证明在这个架构下最好
    }
    
    # 获取所有的参数组合
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    
    print(f"Total combinations to search: {len(combinations)}")
    
    csv_file = os.path.join(current_dir, "search_results.csv")
    
    # 如果文件不存在则写入表头
    if not os.path.exists(csv_file):
        with open(csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['learning_rate', 'weight_decay', 'hidden_dim', 'activation', 'best_val_acc', 'time_taken_s'])
            
    best_overall_acc = 0.0
    best_config = None

    for idx, combo in enumerate(combinations):
        config = {
            'epochs': 20,              # 搜索阶段建议用 20 epochs 快速试探
            'batch_size': 128,
            'use_warmup': True,        # 开启余弦退火和Warmup
            'momentum': 0.9,           # 开启Momentum
            'dropout_rate': 0.0,       # 禁用Dropout
            'seed': 42,
            'save_path': os.path.join(current_dir, f'model_search_{idx}.npy')
        }
        
        # 将当前的搜索参数填入 config
        for i, key in enumerate(keys):
            config[key] = combo[i]
            
        print("\n" + "*"*60)
        print(f"Running Experiment {idx+1}/{len(combinations)}")
        print("*"*60)
        
        start_time = time.time()
        
        # 运行训练
        try:
            history, best_weights = train_model(X_train, y_train, X_val, y_val, config)
            best_val_acc = max(history['val_acc'])
            
            # 如果是史上最好，将其复制为 final_best_model
            if best_val_acc > best_overall_acc:
                best_overall_acc = best_val_acc
                best_config = config
                np.save(os.path.join(current_dir, 'best_model.npy'), best_weights)
                print(f">>> New OVERALL Best Val Acc: {best_overall_acc:.4f} <<<")
                
        except Exception as e:
            print(f"Experiment {idx+1} failed with error: {e}")
            best_val_acc = 0.0
            
        time_taken = time.time() - start_time
        
        # 结果追加写入 CSV（防中断）
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                config['learning_rate'], 
                config['weight_decay'], 
                config['hidden_dim'], 
                config['activation'], 
                f"{best_val_acc:.4f}", 
                f"{time_taken:.2f}"
            ])
            
        # 跑完就删掉临时权重，省空间
        if os.path.exists(config['save_path']):
            os.remove(config['save_path'])

    print("\n" + "="*60)
    print("Grid Search Completed!")
    print(f"Best Val Acc: {best_overall_acc:.4f}")
    print("Best Configuration:")
    for k, v in best_config.items():
        print(f"  {k}: {v}")
    print("="*60)

if __name__ == "__main__":
    run_grid_search()
