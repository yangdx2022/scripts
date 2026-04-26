import numpy as np

class MLP:
    def __init__(self, input_dim, hidden_dim, num_classes, activation='relu', dropout_rate=0.0, seed=42):
        """
        初始化三层 MLP (即包含1个隐藏层的神经网络)
        """
        np.random.seed(seed)
        self.activation_name = activation.lower()
        self.dropout_rate = dropout_rate
        
        # 权重初始化
        # 对于 ReLU，He initialization 效果更好；对于 Tanh，Xavier/Glorot initialization 更好
        if self.activation_name == 'relu':
            scale1 = np.sqrt(2.0 / input_dim)
        else: # tanh
            scale1 = np.sqrt(1.0 / input_dim)
            
        self.W1 = np.random.randn(input_dim, hidden_dim) * scale1
        self.b1 = np.zeros((1, hidden_dim))
        
        # 输出层权重初始化 (通常可以使用 Xavier 或更小的尺度)
        scale2 = np.sqrt(1.0 / hidden_dim)
        self.W2 = np.random.randn(hidden_dim, num_classes) * scale2
        self.b2 = np.zeros((1, num_classes))
        
        # 缓存前向传播中的中间变量，反向传播时需要使用
        self.cache = {}

    def _relu(self, Z):
        return np.maximum(0, Z)

    def _tanh(self, Z):
        return np.tanh(Z)

    def forward(self, X, is_train=False):
        """
        前向传播
        输入: X, shape (batch_size, input_dim)
        输出: logits, shape (batch_size, num_classes)
        """
        # 第一层：线性变换
        Z1 = np.dot(X, self.W1) + self.b1
        
        # 第一层：激活函数
        if self.activation_name == 'relu':
            A1 = self._relu(Z1)
        elif self.activation_name == 'tanh':
            A1 = self._tanh(Z1)
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")
            
        # Dropout (仅在训练时启用)
        dropout_mask = None
        if is_train and self.dropout_rate > 0.0:
            dropout_mask = (np.random.rand(*A1.shape) > self.dropout_rate) / (1.0 - self.dropout_rate)
            A1 = A1 * dropout_mask
            
        # 第二层(输出层)：线性变换
        Z2 = np.dot(A1, self.W2) + self.b2
        
        # 将中间结果保存到 cache，方便之后写反向传播
        self.cache = {
            'X': X,
            'Z1': Z1,
            'A1': A1,
            'Z2': Z2,
            'dropout_mask': dropout_mask
        }
        
        return Z2

    def compute_loss(self, logits, y, weight_decay=0.0):
        """
        计算带 L2 正则化的交叉熵损失，并返回预测概率。
        输入:
            logits: shape (batch_size, num_classes)
            y: shape (batch_size,), 真实标签索引
        """
        N = logits.shape[0]
        
        # 数值稳定的 softmax
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted_logits)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        # 交叉熵损失
        corect_logprobs = -np.log(probs[range(N), y] + 1e-8)
        data_loss = np.sum(corect_logprobs) / N
        
        # L2 正则化
        reg_loss = 0.5 * weight_decay * (np.sum(self.W1 * self.W1) + np.sum(self.W2 * self.W2))
        
        total_loss = data_loss + reg_loss
        return total_loss, probs

    def backward(self, probs, y, weight_decay=0.0):
        """
        反向传播，计算并存储梯度。
        输入:
            probs: shape (batch_size, num_classes), softmax 输出的概率
            y: shape (batch_size,), 真实标签
        """
        N = probs.shape[0]
        
        # 获取前向传播的缓存
        X = self.cache['X']
        Z1 = self.cache['Z1']
        A1 = self.cache['A1']
        dropout_mask = self.cache.get('dropout_mask', None)
        
        # 1. 计算输出层的梯度 dZ2 (Softmax + Cross Entropy)
        dZ2 = probs.copy()
        dZ2[range(N), y] -= 1
        dZ2 /= N
        
        # 2. 计算第二层权重梯度 dW2, db2
        dW2 = np.dot(A1.T, dZ2) + weight_decay * self.W2
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        # 3. 误差反向传播到隐藏层 dA1
        dA1 = np.dot(dZ2, self.W2.T)
        
        # 如果前向传播时用了 Dropout，反向传播时也要乘上相同的 mask
        if dropout_mask is not None:
            dA1 = dA1 * dropout_mask
        
        # 4. 计算第一层激活函数的导数 dZ1
        if self.activation_name == 'relu':
            dZ1 = dA1 * (Z1 > 0)
        elif self.activation_name == 'tanh':
            dZ1 = dA1 * (1 - np.power(A1, 2))
            
        # 5. 计算第一层权重梯度 dW1, db1
        dW1 = np.dot(X.T, dZ1) + weight_decay * self.W1
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        # 将梯度存入字典
        self.grads = {
            'W1': dW1,
            'b1': db1,
            'W2': dW2,
            'b2': db2
        }

    def step(self, learning_rate):
        """
        使用 SGD 更新权重
        """
        self.W1 -= learning_rate * self.grads['W1']
        self.b1 -= learning_rate * self.grads['b1']
        self.W2 -= learning_rate * self.grads['W2']
        self.b2 -= learning_rate * self.grads['b2']

if __name__ == "__main__":
    # 测试 MLP 初始化和前向传播
    batch_size = 64
    input_dim = 12288  # 64*64*3
    hidden_dim = 256
    num_classes = 10
    
    # 创建模拟数据
    np.random.seed(0)
    X_dummy = np.random.randn(batch_size, input_dim)
    y_dummy = np.random.randint(0, num_classes, size=batch_size)
    
    # 建立模型
    model = MLP(input_dim, hidden_dim, num_classes, activation='relu')
    
    print("="*40)
    print("Testing Training Step (Forward -> Loss -> Backward -> Update)")
    
    learning_rate = 0.1
    weight_decay = 1e-4
    
    for i in range(5):
        # 1. Forward
        logits = model.forward(X_dummy)
        # 2. Loss
        loss, probs = model.compute_loss(logits, y_dummy, weight_decay)
        # 3. Backward
        model.backward(probs, y_dummy, weight_decay)
        # 4. Update
        model.step(learning_rate)
        
        print(f"Step {i}, Loss: {loss:.4f}")
        
    print("="*40)
