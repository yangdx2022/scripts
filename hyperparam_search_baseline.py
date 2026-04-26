import os
import numpy as np
import time
import csv
import itertools
from dataset import load_eurosat, stratified_split
from train import train_model

def run_grid_search_baseline():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    
    print("Loading dataset for baseline hyperparameter search...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y, seed=42)
    
    # 注意：在基线版本中，我们没有使用零均值标准化
    # 这是最初的、最朴素的配置
    
    # 搜索空间定义
    param_grid = {
        'learning_rate': [0.1, 0.05, 0.01],
        'hidden_dim': [128, 256, 512],
        'weight_decay': [1e-5, 1e-4, 1e-3],
        'activation': ['relu', 'tanh']
    }
    
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    
    print(f"Total combinations to search: {len(combinations)}")
    csv_file = os.path.join(current_dir, "search_results_baseline.csv")
    
    if not os.path.exists(csv_file):
        with open(csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['learning_rate', 'hidden_dim', 'weight_decay', 'activation', 'best_val_acc', 'time_taken_s'])
            
    best_overall_acc = 0.0
    best_config = None

    for idx, combo in enumerate(combinations):
        config = {
            'epochs': 20,
            'batch_size': 128,
            'lr_decay_epochs': 10,
            'lr_decay_rate': 0.5,
            'use_warmup': False,       # 不使用 Warmup
            'momentum': 0.0,           # 不使用 Momentum
            'seed': 42,
            'save_path': os.path.join(current_dir, f'model_search_base_{idx}.npy')
        }
        
        for i, key in enumerate(keys):
            config[key] = combo[i]
            
        print(f"\nRunning Experiment {idx+1}/{len(combinations)}")
        
        start_time = time.time()
        try:
            history, best_weights = train_model(X_train, y_train, X_val, y_val, config)
            best_val_acc = max(history['val_acc'])
            
            if best_val_acc > best_overall_acc:
                best_overall_acc = best_val_acc
                best_config = config
                np.save(os.path.join(current_dir, 'best_model_baseline.npy'), best_weights)
                
        except Exception as e:
            print(f"Experiment {idx+1} failed: {e}")
            best_val_acc = 0.0
            
        time_taken = time.time() - start_time
        
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                config['learning_rate'], 
                config['hidden_dim'], 
                config['weight_decay'], 
                config['activation'], 
                f"{best_val_acc:.4f}", 
                f"{time_taken:.2f}"
            ])
            
        if os.path.exists(config['save_path']):
            os.remove(config['save_path'])

    print(f"\nBaseline Grid Search Completed! Best Val Acc: {best_overall_acc:.4f}")

if __name__ == "__main__":
    run_grid_search_baseline()
