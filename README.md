# DeepMIMO Custom Scenarios

基于 DeepMIMO 框架的自定义场景和信道生成脚本。

## 项目结构

```
deepmimo_my/
├── deepmimo_scenarios/       # DeepMIMO 场景数据
│   ├── city_0_newyork_28/    # 纽约城市场景 (28GHz)
│   ├── city_1_losangeles_28/ # 洛杉矶城市场景 (28GHz)
│   └── city_2_chicago_28/    # 芝加哥城市场景 (28GHz)
├── generate_from_scenarios.py # 信道生成主脚本
├── load_data.py              # 数据加载工具
├── read_data.py              # 数据读取工具
└── original_data.py          # 原始数据处理
```

## 功能特性

- ✅ **多城市场景支持**: 纽约、洛杉矶、芝加哥（28GHz 毫米波频段）
- ✅ **MIMO信道生成**: 基于射线追踪数据快速生成信道矩阵
- ✅ **NumPy 格式导出**: 自动保存为压缩的 .npz 格式
- ✅ **多 TX 配置**: 支持多个发射端配置的信道数据

## 快速开始

### 1. 安装依赖

```bash
pip install deepmimo numpy
```

### 2. 生成信道数据

```bash
python generate_from_scenarios.py
```

### 3. 输出示例

```
Loading TXRX PAIR: TXset 1 (tx_idx 0) & RXset 0 (rx_idxs 31719)
Generating channels: 100%|█████████████████████████| 31719/31719 [00:00<00:00, 64515.93it/s]
✓ Channel data saved to deepmimo_scenarios/city_0_newyork_28/channels.npz
  - Saved 3 channel matrices
  - channel_0: shape (31719, 1, 8, 1), size 1.94 MB
```

## 生成的数据格式

### 信道矩阵维度
`[n_users, n_ue_antennas, n_bs_antennas, n_subcarriers]`

**示例**: `(31719, 1, 8, 1)`
- **31,719**: 接收点数量（网格位置）
- **1**: UE 天线数（单天线）
- **8**: BS 天线数（8 天线基站）
- **1**: 子载波数（单频点）

### 文件格式
- **压缩 NumPy (.npz)**: 推荐，体积小，加载快
- 每个 TX 配置单独保存为一个矩阵

## 使用场景

- 📡 5G/6G MIMO 系统仿真
- 🤖 AI 驱动的信道建模研究
- 📊 波束赋形算法开发
- 🗺️ 城市无线环境覆盖分析

## 场景详情

| 场景 | 频率 | 城市 | 接收点数 | TX Sets |
|------|------|------|----------|---------|
| city_0_newyork_28 | 28 GHz | 纽约 | ~31,719 | 3 |
| city_1_losangeles_28 | 28 GHz | 洛杉矶 | TBD | TBD |
| city_2_chicago_28 | 28 GHz | 芝加哥 | TBD | TBD |

## 依赖项

- Python 3.11+
- DeepMIMO (pre-release version)
- NumPy
- SciPy (可选，用于 MATLAB 格式导出)

## 许可证

本项目遵循原 DeepMIMO 项目的许可协议。

## 参考

- DeepMIMO: https://github.com/DeepMIMO/DeepMIMO
- DeepMIMO 官网：https://deepmimo.net/
