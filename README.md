如何使用——PHM轴承寿命预测—python
基于cnn+bilstm+att做的轴承寿命预测，包含数据处理，模型构建

***

## 、声明：文章代码仅供参考

***![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c92d98d5fc92489780c8d0b654ad37e8.png)
PHM轴承寿命预测—python
基于cnn+bilstm+att做的轴承寿命预测，包含数据处理，模型构建。。如果可以，根据自己的需要更改模型。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/447ea15f49904051a54f9dfdede82ca6.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2e8b741dea9646b3b42866337c951a22.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/740cff8864b5456a89d57b106b7962f0.png)
构建一个基于CNN+BiLSTM+Attention的轴承寿命预测系统。以下是详细的步骤和完整的代码示例。

### 步骤概述
1. **安装依赖**
2. **准备数据集**
3. **数据处理**
4. **模型构建**
5. **训练模型**
6. **评估模型**
7. **构建GUI应用程序**
8. **运行应用程序**

### 1. 安装依赖
首先确保你已经安装了必要的库，包括PyTorch、NumPy、Pandas和其他相关库。

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn PyQt5
```

### 2. 准备数据集
假设你已经有了一个轴承寿命预测的数据集。数据集应该包含特征（传感器数据）和标签（剩余使用寿命）。这里我们使用一个模拟数据集来演示。

### 3. 数据处理
我们需要对数据进行预处理，包括标准化、分割训练集和验证集等。

#### 数据处理

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader

# 模拟数据集生成函数
def generate_synthetic_data(num_samples=1000, num_features=100):
    X = np.random.rand(num_samples, num_features)
    y = np.random.randint(0, 100, num_samples)  # 假设寿命在0到100之间
    return X, y

class BearingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 生成模拟数据
X, y = generate_synthetic_data()

# 标准化数据
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 分割训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

train_dataset = BearingDataset(X_train, y_train)
val_dataset = BearingDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
```

### 4. 模型构建
构建基于CNN+BiLSTM+Attention的模型。

#### 模型定义

```python
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, feature_dim, step_dim, bias=True, **kwargs):
        super(Attention, self).__init__(**kwargs)
        
        self.supports_masking = True
        self.bias = bias
        self.feature_dim = feature_dim
        self.step_dim = step_dim
        self.features_dim = 0
        
        weight = torch.zeros(feature_dim, 1)
        nn.init.xavier_uniform_(weight)
        self.weight = nn.Parameter(weight)
        
        if bias:
            self.b = nn.Parameter(torch.zeros(step_dim))
            
    def forward(self, x, mask=None):
        feature_dim = self.feature_dim 
        step_dim = self.step_dim

        eij = torch.mm(
            x.contiguous().view(-1, feature_dim), 
            self.weight
        ).view(-1, step_dim)
        
        if self.bias:
            eij = eij + self.b
            
        eij = torch.tanh(eij)
        a = torch.exp(eij)
        
        if mask is not None:
            a = a * mask

        a = a / torch.sum(a, 1, keepdim=True) + 1e-10

        weighted_input = x * torch.unsqueeze(a, -1)
        return torch.sum(weighted_input, 1)

class CNN_BiLSTM_Attention_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout_prob):
        super(CNN_BiLSTM_Attention_Model, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        self.bi_lstm = nn.LSTM(input_dim*4, hidden_dim, layer_dim, bidirectional=True, dropout=dropout_prob, batch_first=True)
        
        self.attention = Attention(hidden_dim*2, input_dim//4)
        
        self.fc = nn.Linear(hidden_dim*2, output_dim)
    
    def forward(self, x):
        x = x.unsqueeze(1)  # 添加通道维度 (batch_size, seq_len) -> (batch_size, 1, seq_len)
        x = self.cnn(x)     # (batch_size, 128, seq_len//4)
        x = x.permute(0, 2, 1)  # (batch_size, seq_len//4, 128)
        h0 = torch.zeros(self.layer_dim*2, x.size(0), self.hidden_dim).requires_grad_()
        c0 = torch.zeros(self.layer_dim*2, x.size(0), self.hidden_dim).requires_grad_()
        out, _ = self.bi_lstm(x, (h0.detach(), c0.detach()))  # (batch_size, seq_len//4, hidden_dim*2)
        attn_out = self.attention(out)  # (batch_size, hidden_dim*2)
        out = self.fc(attn_out)         # (batch_size, output_dim)
        return out
```

### 5. 训练模型
定义训练循环并训练模型。

#### 训练代码

```python
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

input_dim = X_train.shape[1]
hidden_dim = 128
layer_dim = 2
output_dim = 1
dropout_prob = 0.2

model = CNN_BiLSTM_Attention_Model(input_dim, hidden_dim, layer_dim, output_dim, dropout_prob).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for i, (inputs, labels) in enumerate(train_loader):
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs.squeeze(), labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}')
```

### 6. 评估模型
定义评估循环并评估模型性能。

#### 评估代码

```python
model.eval()
total_loss = 0.0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs.squeeze(), labels)
        total_loss += loss.item()

print(f'Validation Loss: {total_loss/len(val_loader):.4f}')
```

### 7. 构建GUI应用程序
使用PyQt5构建一个简单的GUI应用程序，允许用户上传数据并查看预测结果。

#### GUI 应用程序

```python
[<title="Bearing Lifetime Prediction GUI using CNN-BiLSTM-Attention">]
import sys
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
import cv2
import torch

class BearingLifetimePredictionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Bearing Lifetime Prediction Using CNN-BiLSTM-Attention")
        self.setGeometry(100, 100, 800, 600)

        self.upload_button = QPushButton("Upload CSV File", self)
        self.upload_button.clicked.connect(self.upload_csv)
        self.predict_button = QPushButton("Predict Lifetime", self)
        self.predict_button.clicked.connect(self.predict_lifetime)
        self.predict_button.setEnabled(False)
        self.result_label = QLabel(self)

        layout = QVBoxLayout()
        layout.addWidget(self.upload_button)
        layout.addWidget(self.predict_button)
        layout.addWidget(self.result_label)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # Load pre-trained model
        input_dim = 100  # Adjust according to your data features
        hidden_dim = 128
        layer_dim = 2
        output_dim = 1
        dropout_prob = 0.2

        self.model = CNN_BiLSTM_Attention_Model(input_dim, hidden_dim, layer_dim, output_dim, dropout_prob)
        self.model.load_state_dict(torch.load('bearing_model.pth'))
        self.model.eval()

    def upload_csv(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "CSV Files (*.csv);;All Files (*)", options=options)
        if file_name:
            self.file_path = file_name
            self.predict_button.setEnabled(True)

    def predict_lifetime(self):
        if hasattr(self, 'file_path'):
            data = pd.read_csv(self.file_path)
            X = data.values

            # Standardize the data
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Convert to tensor
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                prediction = self.model(X_tensor).item()

            self.result_label.setText(f"Predicted Remaining Lifetime: {prediction:.2f} hours")
        else:
            QMessageBox.warning(self, "Warning", "Please upload a CSV file first.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BearingLifetimePredictionApp()
    window.show()
    sys.exit(app.exec_())
```

### 解释
1. **安装依赖**：确保安装了所有必要的库。
2. **准备数据集**：假设你已经有了一个轴承寿命预测的数据集。这里我们使用一个模拟数据集来演示。
3. **数据处理**：标准化数据并分割训练集和验证集。
4. **模型构建**：构建基于CNN+BiLSTM+Attention的模型。
5. **训练模型**：定义训练循环并训练模型。
6. **评估模型**：定义评估循环并评估模型性能。
7. **构建GUI应用程序**：
   - 创建主窗口和布局。
   - 添加按钮用于上传CSV文件和进行预测。
   - 实现文件上传功能。
   - 实现预测功能，调用模型进行预测并显示结果。
8. **运行应用程序**：保存上述脚本到一个Python文件中，例如`bearing_prediction_gui.py`，然后运行该脚本：

```bash
python bearing_prediction_gui.py
```

