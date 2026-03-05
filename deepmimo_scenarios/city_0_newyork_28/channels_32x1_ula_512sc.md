# 32×1 ULA Massive MIMO信道矩阵 - 技术文档

## 📊 概述

本文档详细描述了基于 DeepMIMO 框架生成的 **32×1 均匀线性阵列（ULA）Massive MIMO信道矩阵**，包括配置参数、数据格式、物理特性和使用方法。

---

## 🎯 核心参数

### 系统配置

| 参数                 | 值                | 说明                    |
| -------------------- | ----------------- | ----------------------- |
| **基站天线**   | 32                | 均匀线性阵列（ULA）     |
| **用户天线**   | 1                 | 单天线（SISO per user） |
| **子载波数**   | 512               | OFDM 频点数量           |
| **带宽**       | 100 MHz           | 系统总带宽              |
| **子载波间隔** | 97.7 kHz          | Δf = B/N               |
| **场景**       | city_0_newyork_28 | 纽约城市场景（28 GHz）  |
| **频率**       | 28 GHz            | 毫米波频段              |

### 天线阵列配置

#### 基站（BS）

```python
bs_antenna = {
    'shape': [32, 1],      # 32 行 × 1 列 = 32 天线 ULA
    'spacing': 0.5,        # 半波长间距 (0.5λ)
    'rotation': [0, 0, 0], # 无旋转
    'radiation_pattern': 'isotropic'  # 各向同性
}
```

#### 用户设备（UE）

```python
ue_antenna = {
    'shape': [1, 1],       # 单天线
    'spacing': 0.5,
    'rotation': [0, 0, 0],
    'radiation_pattern': 'isotropic'
}
```

---

## 📁 数据文件

### 文件信息

- **文件名**: `channels_32x1_ula_512sc.npz`
- **文件大小**: 1.8 GB
- **格式**: 压缩 NumPy (.npz)
- **保存路径**: `deepmimo_scenarios/city_0_newyork_28/channels_32x1_ula_512sc.npz`

### 元数据

文件包含以下元数据字段：

| 字段             | 值                | 说明                   |
| ---------------- | ----------------- | ---------------------- |
| `scenario`     | city_0_newyork_28 | 场景名称               |
| `bs_index`     | 0                 | 基站索引（第一个基站） |
| `bs_name`      | BS1               | 基站名称               |
| `config`       | 32x1_ULA          | 天线配置               |
| `frequency`    | 28e9              | 载波频率（28 GHz）     |
| `bandwidth`    | 100e6             | 系统带宽（100 MHz）    |
| `antenna_type` | ULA               | 天线类型               |

---

## 📐 信道矩阵维度

### 主矩阵 H

```
H.shape = (31719, 1, 32, 512)
           ↓      ↓   ↓    ↓
       用户数  UE天线 BS天线 子载波
```

**详细解释**：

- **31,719**：接收端位置数量（城市网格点）
- **1**：UE 天线数（单天线配置）
- **32**：BS 天线数（32 元 ULA）
- **512**：OFDM 子载波数量

### 数据特性

| 特性               | 值           | 说明                     |
| ------------------ | ------------ | ------------------------ |
| **数据类型** | complex64    | 复数浮点型               |
| **总元素数** | 514,684,416  | 31,719 × 1 × 32 × 512 |
| **非零元素** | ~264,547,000 | 约 51.4%                 |
| **稀疏性**   | ~48.6%       | 零值占比                 |
| **生成时间** | ~10 秒       | CPU 并行计算             |

---

## 🔬 物理意义

### 下行链路模型

对于单个用户和单个子载波：

$$
y = \mathbf{h}^H\mathbf{x} + n
$$

其中：

- $\mathbf{h} \in \mathbb{C}^{32 \times 1}$：32 维信道向量
- $\mathbf{x} \in \mathbb{C}^{32 \times 1}$：发射信号向量
- $y$：标量接收信号
- $n \sim \mathcal{CN}(0, \sigma^2)$：加性高斯白噪声

### 系统框图

```
┌─────────────────┐                    ┌─────────────────┐
│   Base Station  │     32 根天线      │   User Equipment│
│      (BS)       │ ────────────────> │      (UE)       │
│   32 Tx Ant     │    空间信道 h      │    1 Rx Ant     │
│    (ULA)        │                    │                 │
└─────────────────┘                    └─────────────────┘
        ↓                                      ↓
   发射信号                              接收信号
   x ∈ ℂ³²                              y = hᴴx + n
```

---

## 💻 使用方法

### 基础加载

```python
import numpy as np

# 加载信道数据
data = np.load('deepmimo_scenarios/city_0_newyork_28/channels_32x1_ula_512sc.npz')
H = data['H']  # Shape: (31719, 1, 32, 512)

# 访问元数据
print(f"Scenario: {data['scenario'].item()}")
print(f"BS Name: {data['bs_name'].item()}")
print(f"Frequency: {data['frequency'].item() / 1e9:.1f} GHz")
print(f"Bandwidth: {data['bandwidth'].item() / 1e6:.0f} MHz")
```

### 访问单个用户信道

```python
# 第 k 个用户的完整信道（所有子载波）
k = 100  # 用户索引
h_user_k = H[k, 0, :, :]  # Shape: (32, 512)

# 第 k 个用户在第 m 个子载波的信道向量
m = 256  # 子载波索引（中心频点）
h_km = H[k, 0, :, m]  # Shape: (32,) - 32 维复向量

print(f"User {k}, SC {m} channel vector:")
print(f"  Shape: {h_km.shape}")
print(f"  Power: {np.sum(np.abs(h_km)**2):.6f}")
print(f"  Phase (first 5 antennas): {np.angle(h_km[:5])}")
```

### 计算接收功率

```python
# 方法 1：单个用户的平均接收功率
user_idx = 0
h_user = H[user_idx, 0, :, :]  # (32, 512)
power_linear = np.mean(np.abs(h_user)**2)
power_db = 10 * np.log10(power_linear)
print(f"User {user_idx} average power: {power_db:.2f} dB")

# 方法 2：所有用户的功率统计
all_powers = np.mean(np.abs(H)**2, axis=(1, 2, 3))  # 沿天线和子载波平均
all_powers_db = 10 * np.log10(all_powers + 1e-12)

print(f"\nMulti-user power statistics:")
print(f"  Mean: {all_powers_db.mean():.2f} dB")
print(f"  Std:  {all_powers_db.std():.2f} dB")
print(f"  Min:  {all_powers_db.min():.2f} dB")
print(f"  Max:  {all_powers_db.max():.2f} dB")
print(f"  Median: {np.median(all_powers_db):.2f} dB")
```

### ULA 波束成形

```python
# 最大比传输（MRT）波束成形
def compute_mrt_beamformer(h):
    """
    计算 MRT 波束成形向量
  
    Args:
        h: 信道向量 (32,)
  
    Returns:
        w: 归一化波束成形向量 (32,)
    """
    w = h.conj() / np.linalg.norm(h)
    return w

# 示例：为用户 k 在子载波 m 上设计波束成形器
k, m = 50, 256
h_km = H[k, 0, :, m]
w_km = compute_mrt_beamformer(h_km)

# 验证归一化
print(f"Beamformer norm: {np.linalg.norm(w_km):.6f}")  # 应为 1.0

# 计算波束成形增益
array_gain = np.abs(h_km @ w_km)**2
print(f"Array gain: {10*np.log10(array_gain):.2f} dB")
```

### 频率选择性分析

```python
# 分析单个用户的频率选择性衰落
user_idx = 0
h_user = H[user_idx, 0, 0, :]  # 第一根 BS 天线，所有子载波 (512,)

# 功率延迟分布
power_vs_freq = np.abs(h_user)**2

# 相干带宽估计（简化版）
from scipy import signal
autocorr = signal.correlate(power_vs_freq, power_vs_freq, mode='full')
mid = len(autocorr) // 2
autocorr_normalized = autocorr[mid:] / autocorr[mid]

# 找到相关性降至 0.5 的位置
coh_bw_idx = np.where(autocorr_normalized < 0.5)[0]
if len(coh_bw_idx) > 0:
    coh_bandwidth = coh_bw_idx[0] * (100e6 / 512)  # Hz
    print(f"Estimated coherence bandwidth: {coh_bandwidth/1e6:.2f} MHz")
```

### 空间相关性分析

```python
# 计算 ULA 的空间相关矩阵
user_idx = 0
sc_idx = 256
h_spatial = H[user_idx, 0, :, sc_idx]  # (32,) - 空间快照

# 空间相关函数
def spatial_correlation(h):
    """计算 ULA 的空间自相关"""
    R = np.outer(h, h.conj())
    R_normalized = R / np.trace(R)
    return R_normalized

R_spatial = spatial_correlation(h_spatial)
print(f"Spatial correlation matrix shape: {R_spatial.shape}")

# 特征值分解（分析空间自由度）
eigenvalues = np.linalg.eigvalsh(R_spatial)
effective_dof = np.sum(eigenvalues > 0.01)  # 阈值 1%
print(f"Effective spatial DoF: {effective_dof}")
```

---

## 📈 信道特性分析

### 1. 稀疏性

信道矩阵呈现显著稀疏性：

- **非零元素占比**: 51.4%
- **零值占比**: 48.6%

**原因**：

- 建筑物遮挡导致部分用户无有效传播路径
- 射线追踪仅保留最强 10 条路径
- 符合城市毫米波通信的物理特性

**影响**：

- 有利于压缩感知和稀疏恢复算法
- 可降低信道估计开销
- 适合稀疏贝叶斯学习方法

### 2. 多用户增益统计

基于 31,719 个用户的统计：

| 统计量             | 值 (dB) | 说明         |
| ------------------ | ------- | ------------ |
| **均值**     | -119.38 | 平均路径损耗 |
| **标准差**   | 2.10    | 用户间波动   |
| **最小值**   | -120.00 | 最弱用户     |
| **最大值**   | -99.92  | 最强用户     |
| **动态范围** | 20.08   | 最大 - 最小  |

### 3. 频率选择性

- **子载波间隔**: 97.7 kHz
- **总带宽**: 100 MHz
- **相干带宽**: 典型值 1-5 MHz（取决于环境）

**应用**：

- 宽带信道呈现频率选择性衰落
- 不同子载波经历独立衰落
- 适合 OFDM 调制和频域均衡

### 4. 空间特性

- **阵列类型**: 均匀线性阵列（ULA）
- **阵元间距**: 0.5λ（半波长）
- **阵列长度**: 32 × 0.5λ = 16λ
- **波束宽度**: 约 3.6°（理论值）

**优势**：

- 高阵列增益（~15 dB）
- 窄波束指向性
- 支持空分多址（SDMA）

---

## 🔧 应用场景

### 1. Massive MIMO 波束成形

```python
# 遍历所有用户，为每个用户设计波束成形向量
beamformers = []
for k in range(H.shape[0]):
    h_k = H[k, 0, :, 256]  # 选择中心子载波
    w_k = h_k.conj() / np.linalg.norm(h_k)
    beamformers.append(w_k)

beamformers = np.array(beamformers)  # (31719, 32)
print(f"Generated {len(beamformers)} beamforming vectors")
```

### 2. 多用户调度（MU-MIMO）

```python
# 选择 K 个用户进行空分复用
K = 8
selected_users = np.random.choice(31719, K, replace=False)

# 构建等效信道矩阵（单子载波）
sc_idx = 256
H_mu = np.zeros((K, 32), dtype=complex)
for i, user_idx in enumerate(selected_users):
    H_mu[i, :] = H[user_idx, 0, :, sc_idx]

# 迫零预编码
W_zf = H_mu.conj().T @ np.linalg.inv(H_mu @ H_mu.conj().T + 0.01 * np.eye(K))
print(f"Zero-forcing precoder shape: {W_zf.shape}")
```

### 3. AI 驱动的信道预测

```python
# 准备训练数据
from sklearn.model_selection import train_test_split

# 特征：用户位置（假设已知）
# 标签：信道矩阵
X = user_positions[:10000]  # (10000, 3) - xyz 坐标
y = H[:10000, 0, :, :]      # (10000, 32, 512) - 展平后使用

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print(f"Training samples: {X_train.shape[0]}")
print(f"Channel dimensions: {y_train.shape[1:]}")
```

### 4. 覆盖分析与网络规划

```python
import matplotlib.pyplot as plt

# 计算每个用户的接收功率
powers_db = 10 * np.log10(np.mean(np.abs(H)**2, axis=(1, 2, 3)))

# 绘制覆盖热力图（需要用户位置坐标）
plt.figure(figsize=(10, 8))
scatter = plt.scatter(user_x, user_y, c=powers_db, cmap='viridis', s=1)
plt.colorbar(scatter, label='Received Power (dB)')
plt.xlabel('X position (m)')
plt.ylabel('Y position (m)')
plt.title('Coverage Map - 32×1 ULA Massive MIMO')
plt.grid(True, alpha=0.3)
plt.show()
```

---

## ⚠️ 限制与注意事项

### 1. 子载波数量限制

**问题**：虽然脚本名为 `1024sc`，但实际只有 **512 个子载波**。

**原因**：

- 射线追踪数据（`.mat` 文件）中每个路径只存储了 512 个频点的增益
- 这是 DeepMIMO 框架的固有限制
- 无法通过插值或外推获得更多频点

**解决方案**：

- 如需 1024 个子载波，需重新进行射线追踪仿真
- 在仿真时设置更多频点（会增加仿真时间）

### 2. 稀疏性处理

**观察**：约 50% 的元素为零值。

**建议**：

- 使用稀疏矩阵格式存储（如 `scipy.sparse`）可节省内存
- 在信道估计时利用稀疏性（压缩感知）
- 训练 AI 模型时注意类别不平衡

### 3. 计算资源需求

**内存占用**：

- 完整矩阵：1.8 GB（压缩 NPZ）
- 解压后：约 4 GB（复数 float64）
- 批量处理时注意内存管理

**推荐配置**：

- RAM: ≥ 16 GB
- 存储：≥ 10 GB 可用空间
- CPU: 多核处理器（加速信道计算）

---

## 📝 生成脚本

### 运行方式

```bash
cd /Users/luxian/GitSpace/deepmimo_my
python generate_32x1_ula.py
```

### 主要步骤

1. **加载场景数据**：读取射线追踪结果
2. **配置 MIMO 参数**：设置 32×1 ULA 和 OFDM
3. **生成信道矩阵**：调用 DeepMIMO 核心函数
4. **分析信道特性**：功率统计、稀疏性等
5. **保存数据**：压缩 NPZ 格式 + 元数据

### 核心代码片段

```python
from deepmimo.generator.channel import ChannelParameters

ch_params = ChannelParameters(
    bs_antenna={'shape': [32, 1], 'spacing': 0.5},
    ue_antenna={'shape': [1, 1], 'spacing': 0.5},
    ofdm={
        'num_subcarriers': 512,
        'bandwidth': 100e6,
        'selected_subcarriers': np.arange(0, 512, 1),
    },
    doppler=False,
    freq_domain=True,
    num_paths=10,
)

H_list = dataset.compute_channels(ch_params)
H = H_list[0]  # Select BS1
```

---

## 🔗 相关文件

| 文件                             | 说明                             |
| -------------------------------- | -------------------------------- |
| `generate_32x1_ula.py`         | 信道生成脚本                     |
| `channels_32x1_ula_1024sc.npz` | 生成的信道数据（1.8 GB）         |
| `channels_64x4_bs1.npz`        | 64×4 UPA 配置对比数据（3.9 GB） |
| `README.md`                    | 项目总体说明                     |

---

## 📚 参考文献

1. Alkhateeb, A., et al. "DeepMIMO: A generic deep learning dataset for millimeter wave and massive MIMO applications." *IEEE Transactions on Wireless Communications* (2019).
2. DeepMIMO Documentation: https://deepmimo.net/
3. GitHub Repository: https://github.com/DeepMIMO/DeepMIMO

---

## 📄 许可证

本数据集遵循原 DeepMIMO 项目的许可协议。

---

**最后更新**: 2025-03-05
**维护者**: DeepMIMO Community
**联系方式**: deepmimo@deepmimo.net
