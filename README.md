# 汽车里程数回归预测实验

本项目使用深度学习模型（PyTorch）对汽车 MPG（每加仑英里数）进行回归预测。项目分为五个步骤，从数据下载到结果可视化，完整展示了机器学习项目的标准流程。

## 项目结构

### 01_data_download_and_loading.ipynb

数据下载与加载模块。主要功能包括：

- 从华为云 OBS 下载 Auto-MPG 数据集
- 使用 pandas 读取 CSV 格式的原始数据
- 进行基础数据清洗（处理缺失值）

### 02_data_preprocessing.ipynb

数据预处理模块。主要功能包括：

- 数据归一化处理（标准化）
- 将 Origin 特征转换为独热编码（USA、Europe、Japan）
- 划分训练集和测试集（8:2 比例）
- 将处理后的数据保存为 `.npy` 格式文件

### 03_model_definition.ipynb

模型与数据集定义模块。主要功能包括：

- 定义 `AutoMPGDataset` 数据集类，适配 PyTorch DataLoader
- 定义 `Regression_car` 神经网络模型（三层全连接网络：9→64→64→1）
- 初始化模型并移动到指定设备（CPU/GPU）

### 04_training.ipynb

模型训练与评估模块。主要功能包括：

- 实现训练循环和测试循环
- 使用 RMSprop 优化器和 MSE 损失函数进行模型训练
- 记录训练过程中的损失值（MSE、MAE）
- 保存训练历史和模型权重

### 05_visualization.ipynb

结果可视化模块。主要功能包括：

- 加载训练历史数据
- 绘制训练损失和测试损失曲线
- 展示模型训练效果

## 项目依赖

### Python 版本

- Python 3.13.9（推荐 3.8+）

### 主要依赖包

```
torch>=1.0.0          # PyTorch 深度学习框架
pandas>=1.0.0         # 数据处理和分析
numpy>=1.18.0         # 数值计算
matplotlib>=3.0.0     # 数据可视化
download              # 数据下载工具
```

### 安装依赖

使用 pip 安装：

```bash
pip install torch pandas numpy matplotlib download
```

或创建 `requirements.txt` 文件后安装：

```bash
pip install -r requirements.txt
```

## 启动方式

### 方式一：按顺序执行 Jupyter Notebook（推荐）

1. **启动 Jupyter Notebook**

   ```bash
   jupyter notebook
   ```

2. **按顺序执行以下文件**：

   - `01_data_download_and_loading.ipynb` - 下载并加载数据
   - `02_data_preprocessing.ipynb` - 预处理数据
   - `03_model_definition.ipynb` - 定义模型
   - `04_training.ipynb` - 训练模型
   - `05_visualization.ipynb` - 可视化结果

3. **注意事项**：
   - 确保按顺序执行，因为后续文件依赖前面生成的数据文件
   - 执行 `01` 后会生成 `auto-mpg.data` 文件
   - 执行 `02` 后会生成 `X_train.npy`、`Y_train.npy`、`X_test.npy`、`Y_test.npy` 文件
   - 执行 `04` 后会生成 `training_history.pkl` 和 `model_weights.pth` 文件
   - 执行 `05` 需要先完成 `04` 的训练

### 方式二：使用 JupyterLab

```bash
jupyter lab
```

然后在界面中按顺序打开并执行各个 notebook 文件。

### 方式三：转换为 Python 脚本执行

如果需要批量执行，可以将 notebook 转换为 Python 脚本：

```bash
jupyter nbconvert --to script *.ipynb
```

然后按顺序执行生成的 Python 脚本。

## 输出文件说明

- `auto-mpg.data` - 原始数据集文件
- `X_train.npy` / `Y_train.npy` - 训练集特征和标签
- `X_test.npy` / `Y_test.npy` - 测试集特征和标签
- `training_history.pkl` - 训练历史记录
- `model_weights.pth` - 训练好的模型权重

## 模型架构

- **输入层**：9 个特征（Cylinders, Displacement, Horsepower, Weight, Acceleration, Model Year, USA, Europe, Japan）
- **隐藏层 1**：64 个神经元，ReLU 激活
- **隐藏层 2**：64 个神经元，ReLU 激活
- **输出层**：1 个神经元（MPG 预测值）

## 训练参数

- **优化器**：RMSprop
- **学习率**：0.001
- **损失函数**：MSE (均方误差)
- **批次大小**：32
- **训练轮数**：10 epochs
