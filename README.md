# DeepMIMO Custom Scenarios & Massive MIMO Channel Generation

基于 DeepMIMO 框架的自定义场景信道生成工具，支持从单天线到大规模 MIMO（Massive MIMO）的信道矩阵生成。

## 🌟 项目特性

- ✅ **多城市场景支持**：纽约、洛杉矶、芝加哥（28GHz 毫米波频段）
- ✅ **Massive MIMO信道生成**：支持 64×4、32×4 等大规模天线配置
- ✅ **灵活的天线阵列配置**：UPA（均匀平面阵列）、ULA（均匀线性阵列）
- ✅ **OFDM 频域信道**：支持多子载波配置
- ✅ **高效数据导出**：压缩 NumPy (.npz) 格式，体积小、加载快
- ✅ **多基站支持**：自动处理多 TX-RX 配对场景

## 📁 项目结构

```
deepmimo_my/
├── deepmimo_scenarios/           # DeepMIMO 场景数据目录
│   ├── city_0_newyork_28/        # 纽约城市场景 (28GHz)
│   │   ├── channels.npz          # 原始 SISO 信道 (1×8×1)
│   │   └── channels_64x4_bs1.npz # 64×4 Massive MIMO信道 (3.7GB)
│   ├── city_1_losangeles_28/     # 洛杉矶城市场景 (28GHz)
│   └── city_2_chicago_28/        # 芝加哥城市场景 (28GHz)
├── generate_64x4_mimo.py         # ★ 64×4 Massive MIMO信道生成脚本
├── generate_from_scenarios.py    # 批量信道生成脚本
├── read_data.py                  # 场景数据读取与分析工具
└── load_data.py                  # 基础数据加载工具
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 安装 DeepMIMO 框架（开发版本）
pip install -e /path/to/DeepMIMO

# 或使用 uv（推荐）
uv pip install -e /path/to/DeepMIMO
```

**依赖项**：
- Python 3.11+
- DeepMIMO >= 4.0.0b11
- NumPy >= 1.24
- SciPy (可选，用于 MATLAB 格式支持)

### 2. 读取场景信息

查看场景基本信息、TX/RX 配置和位置数据：

```bash
python read_data.py
```

**输出示例**：
```
================================================================================
【场景基本信息】
================================================================================
频率：28 GHz
带宽：100 MHz
最大反射次数：5
材料数量：9

【TX/RX 配置】
BS1: 天线数=1, 位置数=1 (激活：1)
BS2: 天线数=1, 位置数=1 (激活：1)
BS3: 天线数=1, 位置数=1 (激活：1)
UE_grid: 天线数=1, 位置数=31719 (激活：31719)
```

### 3. 生成 64×4 Massive MIMO信道 ⭐

```bash
python generate_64x4_mimo.py
```

**输出示例**：
```
================================================================================
64×4 Massive MIMO Channel Generation for BS1
================================================================================

Input:  deepmimo_scenarios/city_0_newyork_28/channels.npz
Output: deepmimo_scenarios/city_0_newyork_28/channels_64x4_bs1.npz

Loading Existing Channel Data
✓ Loaded 3 receiver positions
  Found 3 channel sets:
    - channel_0: shape=(31719, 1, 8, 1)
    - channel_1: shape=(31719, 1, 8, 1)
    - channel_2: shape=(31719, 1, 8, 1)

Configuring 64×4 Massive MIMO Parameters
  BS: 8×8 UPA = 64 antennas
  UE: 2×2 UPA = 4 antennas
  Subcarriers: 128 (from 512)

Generating 64×4 Massive MIMO Channel (BS1)
✓ Generated 3 channel matrices in 18.32s
  Selected BS1 channel:
    Shape: (31719, 4, 64, 128)

Channel Analysis
  Users: 31,719
  UE antennas: 4
  BS antennas: 64
  Subcarriers: 128
  
SUCCESS!
File: deepmimo_scenarios/city_0_newyork_28/channels_64x4_bs1.npz
Shape: (31719, 4, 64, 128)
```

## 📊 生成的数据格式

### Massive MIMO信道矩阵维度

```
H.shape = (31719, 4, 64, 128)
          ↓      ↓  ↓   ↓
       用户数  UE 天线 BS 天线 子载波
```

**详细解释**：
- **31,719**：接收端位置数量（城市网格点）
- **4**：UE 天线数（2×2 UPA 阵列）
- **64**：BS 天线数（8×8 UPA 阵列）
- **128**：OFDM 子载波数量（从 512 个中抽取）

### 单用户信道矩阵

对于特定用户 `i` 和子载波 `k`：

```python
H_single = H[i, :, :, k]  # Shape: (4, 64)
```

这表示一个 **4×64** 的复数矩阵，对应：
- **4 行**：UE 的 4 根接收天线
- **64 列**：BS 的 64 根发射天线

### 数学模型

下行链路 MIMO 系统模型：

$$\mathbf{y} = \mathbf{H}\mathbf{x} + \mathbf{n}$$

其中：
- $\mathbf{H} \in \mathbb{C}^{4 \times 64}$：信道矩阵
- $\mathbf{x} \in \mathbb{C}^{64 \times 1}$：发射信号向量
- $\mathbf{y} \in \mathbb{C}^{4 \times 1}$：接收信号向量
- $\mathbf{n} \in \mathbb{C}^{4 \times 1}$：加性高斯白噪声

## 💾 数据加载与使用

### 从 NPZ 文件加载

```python
import numpy as np

# 加载 Massive MIMO信道数据
data = np.load('deepmimo_scenarios/city_0_newyork_28/channels_64x4_bs1.npz')
H = data['H']  # Shape: (31719, 4, 64, 128)

# 获取元数据
bs_name = data['bs_name'].item()  # 'BS1'
config = data['config'].item()     # '64x4'
frequency = data['frequency'].item()  # 28000000000.0 (28 GHz)

print(f"Loaded {H.shape[0]:,} users with {H.shape[1]}×{H.shape[2]} MIMO")
```

### 访问特定用户/子载波的信道

```python
# 第 100 个用户在所有子载波上的信道
user_100 = H[100, :, :, :]  # Shape: (4, 64, 128)

# 第 100 个用户在第 10 个子载波上的信道矩阵
H_100_10 = H[100, :, :, 10]  # Shape: (4, 64)

# 计算信道增益（dB）
power_db = 10 * np.log10(np.mean(np.abs(H_100_10)**2))
print(f"Channel gain: {power_db:.2f} dB")
```

### SVD 分析与空间自由度

```python
# 对单个信道矩阵进行奇异值分解
U, S, Vh = np.linalg.svd(H_100_10)

# 有效空间流数量（阈值为主奇异值的 1%）
spatial_streams = np.sum(S > S[0] * 0.01)
print(f"Spatial DoF: {spatial_streams} streams")

# 条件数（衡量信道病态程度）
condition_number = S[0] / S[-1]
print(f"Condition number: {condition_number:.2f}")
```

## 🔧 天线阵列配置

### 默认配置（64×4）

```python
# 基站：8×8 UPA 阵列（64 天线）
bs_antenna = {
    'shape': [8, 8],      # 8 行 × 8 列
    'spacing': 0.5,       # 半波长间距
    'rotation': [0, 0, 0],
    'radiation_pattern': 'isotropic'
}

# 用户：2×2 UPA 阵列（4 天线）
ue_antenna = {
    'shape': [2, 2],      # 2 行 × 2 列
    'spacing': 0.5,
    'rotation': [0, 0, 0],
    'radiation_pattern': 'isotropic'
}
```

### 其他常见配置

#### 32×4 MIMO（Sub-6 GHz 典型配置）

```python
bs_antenna = {'shape': [4, 8]}  # 4×8 = 32 天线
ue_antenna = {'shape': [2, 2]}  # 4 天线
```

#### 128×1 Massive MIMO（毫米波波束成形）

```python
bs_antenna = {'shape': [16, 8]}  # 16×8 = 128 天线
ue_antenna = {'shape': [1, 1]}   # 单天线
```

#### 256×16 mmWave MIMO

```python
bs_antenna = {'shape': [16, 16]}  # 256 天线
ue_antenna = {'shape': [4, 4]}    # 16 天线
```

## 📈 性能指标

| 指标 | 值 |
|------|-----|
| **用户数量** | 31,719 |
| **信道矩阵总数** | 31,719 × 128 = 4,060,032 |
| **每个矩阵大小** | 4×64 = 256 个复数元素 |
| **总数据量** | ~3.94 GB（压缩后） |
| **生成时间** | ~18 秒 |
| **非零元素占比** | ~51%（稀疏性特征） |

## 🎯 应用场景

### 1. Massive MIMO 波束成形

利用 64 根天线形成高增益窄波束：

```python
# 最大比传输（MRT）波束成形向量
h = H[user_idx, :, :, sc_idx]  # Shape: (4, 64)
w = h.conj().T  # MRT 波束成形向量 (64,)
```

### 2. 多用户 MIMO（MU-MIMO）

同时服务多个用户：

```python
# 构建多用户等效信道矩阵
K_users = 8
H_mu = np.zeros((K_users * 4, 64), dtype=complex)

for k in range(K_users):
    H_k = H[k, :, :, 0]  # 第 k 个用户的信道
    H_mu[k*4:(k+1)*4, :] = H_k

# 迫零预编码
W = H_mu.conj().T @ np.linalg.inv(H_mu @ H_mu.conj().T)
```

### 3. AI 驱动的信道建模

训练深度学习模型预测信道：

```python
# 准备训练数据
X_train = user_positions[:10000]  # 输入：用户位置
y_train = H[:10000, :, :, :]      # 标签：信道矩阵

# 训练神经网络模型
model.fit(X_train, y_train, ...)
```

### 4. 覆盖分析与网络规划

```python
# 计算每个用户的平均接收功率
avg_power = np.mean(np.abs(H)**2, axis=(1, 2, 3))
power_db = 10 * np.log10(avg_power)

# 绘制覆盖热力图
plt.scatter(user_x, user_y, c=power_db, cmap='viridis')
plt.colorbar(label='Received Power (dB)')
```

## 🗂️ 场景详情

| 场景 ID | 频率 | 城市 | 接收点数 | TX Sets | 文件大小 |
|---------|------|------|----------|---------|----------|
| `city_0_newyork_28` | 28 GHz | 纽约 | 31,719 | 3 | ~3.9 GB |
| `city_1_losangeles_28` | 28 GHz | 洛杉矶 | TBD | TBD | TBD |
| `city_2_chicago_28` | 28 GHz | 芝加哥 | TBD | TBD | TBD |

## 📝 脚本说明

### `generate_64x4_mimo.py` ⭐

**功能**：从现有射线追踪数据生成 64×4 Massive MIMO信道矩阵

**主要步骤**：
1. 加载场景数据和原始信道
2. 配置 64×4 MIMO 参数
3. 调用 DeepMIMO 核心函数生成信道
4. 分析信道特性（SVD、增益统计）
5. 保存为压缩 NPZ 格式

**运行时间**：~18 秒（31k 用户）

### `read_data.py`

**功能**：读取和分析 DeepMIMO 场景数据

**输出内容**：
- 场景基本信息（频率、带宽、材料等）
- TX/RX 配置详情
- 位置数据统计
- MIMO 配置示例

### `generate_from_scenarios.py`

**功能**：批量生成多个场景的信道数据

**适用场景**：需要一次性处理多个城市数据时使用

## 🔍 常见问题

### Q1: 为什么信道矩阵有很多零值？

**答**：这是正常的物理现象。射线追踪场景中，部分用户位置由于建筑物遮挡等原因，没有有效的传播路径，导致信道响应为零。实测数据显示约 50% 的稀疏性符合城市环境特征。

### Q2: 如何更改天线数量？

**答**：修改 `generate_64x4_mimo.py` 中的配置字典：

```python
# 改为 32×4 MIMO
ch_params = ChannelParameters(
    bs_antenna={'shape': [4, 8]},  # 32 天线
    ue_antenna={'shape': [2, 2]},  # 4 天线
    # ... 其他参数
)
```

### Q3: 如何加速信道生成？

**答**：
- 减少 `num_paths` 参数（默认 10 条路径）
- 减少子载波数量
- 使用更少的用户位置（通过索引切片）

### Q4: 导出的文件格式有哪些选择？

**答**：
- **NPZ（推荐）**：`np.savez_compressed()`，体积小、加载快
- **MATLAB**：`scipy.io.savemat()`，适合与 MATLAB 交互
- **Pickle**：序列化完整对象，适合 Python 环境

## 📚 参考资料

- **DeepMIMO GitHub**: https://github.com/DeepMIMO/DeepMIMO
- **DeepMIMO 官网**: https://deepmimo.net/
- **论文引用**:
  ```bibtex
  @article{alkhateeb2019deepmimo,
    title={DeepMIMO: A generic deep learning dataset for millimeter wave and massive MIMO applications},
    author={Alkhateeb, Ahmed and others},
    journal={IEEE Transactions on Wireless Communications},
    year={2019}
  }
  ```

## 📄 许可证

本项目遵循原 DeepMIMO 项目的许可协议。

---

**最后更新**: 2025-03-05  
**维护者**: DeepMIMO Community
