import os
import numpy as np
import time
from dataset import load_eurosat, stratified_split, get_batches
from model import MLP

def evaluate(model, X, y):
    """
    在给定的数据集上评估模型，返回平均 Loss 和 Accuracy
    """
    logits = model.forward(X, is_train=False)
    loss, probs = model.compute_loss(logits, y, weight_decay=0.0)
    preds = np.argmax(probs, axis=1)
    acc = np.mean(preds == y)
    return loss, acc

def train_model(X_train, y_train, X_val, y_val, config):
    """
    完整的训练循环
    """
    print("\n" + "="*50)
    print("Starting Training with config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print("="*50)

    # 1. 初始化模型
    model = MLP(
        input_dim=X_train.shape[1],
        hidden_dim=config['hidden_dim'],
        num_classes=10,
        activation=config.get('activation', 'relu'),
        dropout_rate=config.get('dropout_rate', 0.0),
        seed=config.get('seed', 42)
    )
    
    lr = config['learning_rate']
    use_warmup = config.get('use_warmup', False)
    
    best_val_acc = 0.0
    best_weights = None
    
    # 用于记录曲线数据，方便后续报告画图
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }
    
    start_time = time.time()
    
    for epoch in range(1, config['epochs'] + 1):
        # 学习率调整策略
        if use_warmup:
            # 简单实现：前 5 个 epoch 从 lr*0.1 线性增长到 lr，之后用余弦衰减
            warmup_epochs = min(5, config['epochs'] // 4)
            if epoch <= warmup_epochs:
                current_lr = lr * 0.1 + (lr - lr * 0.1) * ((epoch - 1) / max(1, warmup_epochs - 1))
            else:
                progress = (epoch - warmup_epochs) / max(1, config['epochs'] - warmup_epochs)
                current_lr = lr * 0.5 * (1 + np.cos(np.pi * progress))
        else:
            # 学习率衰减 (例如每过 lr_decay_epochs 衰减为原来的 lr_decay_rate)
            if epoch > 1 and epoch % config['lr_decay_epochs'] == 0:
                lr *= config['lr_decay_rate']
                print(f"Epoch {epoch}: Learning rate decayed to {lr:.6f}")
            current_lr = lr
            
        model.step_lr = current_lr # 仅用于记录或调试
            
        # 训练阶段
        epoch_train_losses = []
        for batch_X, batch_y in get_batches(X_train, y_train, batch_size=config['batch_size'], shuffle=True):
            logits = model.forward(batch_X, is_train=True)
            loss, probs = model.compute_loss(logits, batch_y, weight_decay=config['weight_decay'])
            model.backward(probs, batch_y, weight_decay=config['weight_decay'])
            
            # 手写动量(Momentum)更新，若配置中提供了 momentum
            momentum = config.get('momentum', 0.0)
            if momentum > 0.0:
                if not hasattr(model, 'v_W1'):
                    model.v_W1 = np.zeros_like(model.W1)
                    model.v_b1 = np.zeros_like(model.b1)
                    model.v_W2 = np.zeros_like(model.W2)
                    model.v_b2 = np.zeros_like(model.b2)
                
                model.v_W1 = momentum * model.v_W1 - current_lr * model.grads['W1']
                model.v_b1 = momentum * model.v_b1 - current_lr * model.grads['b1']
                model.v_W2 = momentum * model.v_W2 - current_lr * model.grads['W2']
                model.v_b2 = momentum * model.v_b2 - current_lr * model.grads['b2']
                
                model.W1 += model.v_W1
                model.b1 += model.v_b1
                model.W2 += model.v_W2
                model.b2 += model.v_b2
            else:
                model.step(learning_rate=current_lr)
            
            epoch_train_losses.append(loss)
            
        avg_train_loss = np.mean(epoch_train_losses)
        
        # 验证阶段 (全量验证集)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch:03d}/{config['epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # 深拷贝保存权重，防止后续被修改
            best_weights = {
                'W1': model.W1.copy(),
                'b1': model.b1.copy(),
                'W2': model.W2.copy(),
                'b2': model.b2.copy()
            }
            print(f"  --> New Best Val Acc: {best_val_acc:.4f}! Weights saved in memory.")

    end_time = time.time()
    print(f"Training completed in {(end_time - start_time):.2f}s. Best Val Acc: {best_val_acc:.4f}")
    
    # 训练结束后，将最优权重存入磁盘
    if best_weights is not None:
        save_path = config.get('save_path', 'best_model.npy')
        np.save(save_path, best_weights)
        print(f"Best model weights saved to disk: {save_path}")
        
    return history, best_weights

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "EuroSAT_RGB")
    cache_path = os.path.join(current_dir, "eurosat_data.npz")
    
    print("Loading dataset...")
    X, y, label_map = load_eurosat(data_dir, cache_path=cache_path)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y, seed=42)
    
    # 采用零均值标准化
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    X_train = (X_train - mean) / (std + 1e-8)
    X_val = (X_val - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    
    # 配置字典 (根据网格搜索出的最佳参数，加大 Epoch 进行全面训练)
    config = {
        'epochs': 50,                # 提升为 50 让模型充分收敛
        'batch_size': 128,
        'learning_rate': 0.01,       # 网格搜索最佳学习率
        'use_warmup': True,
        'momentum': 0.9,
        'hidden_dim': 256,           # 网格搜索最佳隐藏层大小
        'weight_decay': 0.01,        # 网格搜索最佳 L2 正则化
        'activation': 'tanh',        # 网格搜索最佳激活函数
        'dropout_rate': 0.0,
        'seed': 42,
        'save_path': 'best_model.npy'
    }
    
    
    # 开始训练
    history, best_w = train_model(X_train, y_train, X_val, y_val, config)
    
    # 简单测试一下历史记录
    np.save('train_history.npy', history)
    print("Training history saved to train_history.npy")
