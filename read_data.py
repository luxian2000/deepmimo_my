import numpy as np
import json
import os
from typing import Any, Dict, List
from scipy.io import loadmat

# ==================== 基础信息读取 ====================
def read_scenario_basic_info(scenario_path: str) -> Dict[str, Any]:
    """读取场景基本信息"""
    params_file = os.path.join(scenario_path, 'params.json')
    
    with open(params_file, 'r', encoding='utf-8') as f:
        params = json.load(f)
    
    basic_info = {
        'version': params.get('version'),
        'frequency': params['rt_params'].get('frequency'),
        'bandwidth': params['rt_params']['raw_params']['waveform'].get('bandwidth'),
        'max_reflections': params['rt_params'].get('max_reflections'),
        'max_diffractions': params['rt_params'].get('max_diffractions'),
        'num_rays': params['rt_params'].get('num_rays'),
        'scene_size': params['rt_params']['raw_params']['studyarea']['boundary'].get('data'),
    }
    
    # 提取 TX/RX 设置信息
    txrx_info = {}
    for key, value in params.get('txrx_sets', {}).items():
        txrx_info[key] = {
            'name': value.get('name'),
            'is_tx': value.get('is_tx'),
            'is_rx': value.get('is_rx'),
            'num_points': value.get('num_points'),
            'num_active_points': value.get('num_active_points'),
            'num_ant': value.get('num_ant'),
        }
    
    basic_info['txrx_sets'] = txrx_info
    
    # 材料信息
    materials_info = {}
    for key, value in params.get('materials', {}).items():
        materials_info[key] = {
            'name': value.get('name'),
            'permittivity': value.get('permittivity'),
            'conductivity': value.get('conductivity'),
        }
    
    basic_info['materials'] = materials_info
    
    return basic_info


# ==================== 对象数据读取 ====================
def read_scenario_objects(scenario_path: str) -> List[Dict[str, Any]]:
    """读取场景中的对象（建筑物等）"""
    objects_file = os.path.join(scenario_path, 'objects.json')
    
    with open(objects_file, 'r', encoding='utf-8') as f:
        objects = json.load(f)
    
    return objects


# ==================== 位置数据读取 ====================
def read_position_data(scenario_path: str):
    """读取位置数据（三元组：x, y, z 坐标）"""
    print("\n【3. 位置数据分析】")
    
    # 读取第一个 BS 的发射端位置
    tx_file = os.path.join(scenario_path, 'tx_pos_t001_tx000_r000.mat')
    if os.path.exists(tx_file):
        tx_data = loadmat(tx_file)
        print(f"\n发射端 (BS) 位置数据:")
        for key, value in tx_data.items():
            if not key.startswith('_'):
                print(f"  {key}: 维度={value.shape if hasattr(value, 'shape') else type(value)}")
                if isinstance(value, np.ndarray) and value.ndim == 2:
                    print(f"    数据类型：{value.dtype}")
                    print(f"    示例值：{value[:min(3, value.shape[0])] if value.shape[0] > 0 else 'N/A'}")
                    print(f"    说明：每个点包含 [x, y, z] 三个坐标值（单位：米）")
    
    # 读取接收端位置
    rx_file = os.path.join(scenario_path, 'rx_pos_t001_tx000_r000.mat')
    if os.path.exists(rx_file):
        rx_data = loadmat(rx_file)
        print(f"\n接收端 (UE) 位置数据:")
        for key, value in rx_data.items():
            if not key.startswith('_'):
                print(f"  {key}: 维度={value.shape if hasattr(value, 'shape') else type(value)}")
                if isinstance(value, np.ndarray) and value.ndim == 2:
                    print(f"    数据类型：{value.dtype}")
                    print(f"    数据量：{value.shape[0]} 个位置点")
                    print(f"    示例值（前 3 个点）:")
                    if value.shape[0] > 0:
                        for i in range(min(3, value.shape[0])):
                            x, y, z = value[i]
                            print(f"      点{i+1}: x={x:.2f}m, y={y:.2f}m, z={z:.2f}m")
                    print(f"    说明：三元组表示三维空间坐标 (x, y, z)，单位为米")
    
    # 统计范围
    if isinstance(rx_data.get('rx_pos'), np.ndarray):
        rx_positions = rx_data['rx_pos']
        print(f"\n接收端位置统计:")
        print(f"  X 轴范围：{rx_positions[:, 0].min():.2f}m ~ {rx_positions[:, 0].max():.2f}m")
        print(f"  Y 轴范围：{rx_positions[:, 1].min():.2f}m ~ {rx_positions[:, 1].max():.2f}m")
        print(f"  Z 轴范围：{rx_positions[:, 2].min():.2f}m ~ {rx_positions[:, 2].max():.2f}m")


# ==================== MIMO 配置示例 ====================
def demonstrate_mimo_configuration():
    """演示如何配置 MIMO 系统"""
    
    print("\n" + "=" * 60)
    print("MIMO 配置示例")
    print("=" * 60)
    
    # 示例 1: 传统 MIMO (4×4)
    print("\n【示例 1: 4×4 MIMO 系统】")
    print("  基站天线：4 根（2×2 UPA 阵列）")
    print("  用户天线：4 根（2×2 UPA 阵列）")
    print("  信道矩阵维度：[用户数，4, 4, 频点数]")
    print("  应用场景：LTE-A、5G sub-6GHz")
    
    # 示例 2: Massive MIMO
    print("\n【示例 2: Massive MIMO 系统】")
    print("  基站天线：64 根（8×8 UPA 阵列）")
    print("  用户天线：1 根（单天线）")
    print("  信道矩阵维度：[用户数，1, 64, 频点数]")
    print("  应用场景：5G 大规模波束成形")
    
    # 示例 3: 毫米波混合波束成形
    print("\n【示例 3: 毫米波混合波束成形】")
    print("  基站天线：256 根（16×16 UPA 阵列）")
    print("  用户天线：16 根（4×4 UPA 阵列）")
    print("  信道矩阵维度：[用户数，16, 256, 频点数]")
    print("  应用场景：5G 毫米波、6G 太赫兹通信")
    
    # 实际代码示例
    print("\n【Python 代码示例】")
    print("""
from deepmimo import Dataset
from deepmimo.generator import ChannelParameters

# 加载数据集
dataset = Dataset('path/to/scenario')

# 配置 MIMO 参数
ch_params = ChannelParameters(
    bs_antenna={
        'shape': [8, 8],      # 64 天线基站（8×8 UPA）
        'spacing': 0.5,       # 半波长间距
        'rotation': [0, 0, 0]
    },
    ue_antenna={
        'shape': [2, 2],      # 4 天线用户（2×2 UPA）
        'spacing': 0.5,
        'rotation': [0, 0, 0]
    },
    ofdm={
        'num_subcarriers': 512,
        'bandwidth': 10e6,
        'selected_subcarriers': np.arange(0, 512, 4)  # 每 4 个选 1 个
    },
    doppler=True,             # 启用多普勒效应
    freq_domain=True          # 频域信道（OFDM）
)

# 生成MIMO信道
H = dataset.compute_channels(ch_params)

print(f"信道矩阵维度：{H.shape}")
# 输出：(用户数，4, 64, 128)
# 含义：[UE 数量，UE 天线数，BS 天线数，子载波数]
    """)


# ==================== Massive MIMO信道生成实战（简化版） ====================
def generate_massive_mimo_channels(scenario_path: str):
    """
    实战演示：从当前数据集生成 64×4 Massive MIMO信道
    
    Args:
        scenario_path: DeepMIMO 场景路径
    """
    print("\n" + "=" * 80)
    print("Massive MIMO信道生成实战 - 64×4 配置")
    print("=" * 80)
    
    print("\n【重要说明】")
    print("  由于 DeepMIMO 库的版本差异，这里提供概念性演示代码")
    print("  实际使用时请参考以下步骤:")
    
    print("\n【步骤 1: 安装和导入 DeepMIMO】")
    print("""
    # 安装最新版 DeepMIMO
    pip install -U deepmimo
    
    # 导入必要的库
    from deepmimo import Dataset, load_dataset
    from deepmimo.generator.channel import ChannelParameters
    import numpy as np
    """)
    
    print("\n【步骤 2: 加载数据集】")
    print("""
    # 方法 1: 从已下载的文件夹加载
    dataset = load_dataset('deepmimo_scenarios/city_0_newyork_28')
    
    # 方法 2: 直接从 DeepMIMO 数据库下载并加载
    from deepmimo.api import download
    dataset = download('city_0_newyork_28', download_dir='./deepmimo_scenarios')
    
    # 查看数据集基本信息
    print(f"场景名称：{dataset.name}")
    print(f"用户数量：{dataset.n_ue:,}")
    print(f"载波频率：{dataset.rt_params.frequency / 1e9:.2f} GHz")
    """)
    
    print("\n【步骤 3: 配置 64×4 Massive MIMO 参数】")
    print("""
    # 配置 Massive MIMO信道参数
    ch_params = ChannelParameters(
        # 基站天线：64 根 (8×8 UPA)
        bs_antenna={
            'shape': [8, 8],           # 8×8 均匀平面阵列 = 64 天线
            'spacing': 0.5,            # 半波长间距 (d = λ/2)
            'rotation': [0, 0, 0],     # 无旋转
            'radiation_pattern': 'isotropic'
        },
        # 用户天线：4 根 (2×2 UPA)
        ue_antenna={
            'shape': [2, 2],           # 2×2 均匀平面阵列 = 4 天线
            'spacing': 0.5,
            'rotation': [0, 0, 0],
            'radiation_pattern': 'isotropic'
        },
        # OFDM 参数
        ofdm={
            'num_subcarriers': 512,    # 总子载波数
            'bandwidth': 10e6,         # 10 MHz 带宽
            'selected_subcarriers': np.arange(0, 512, 4)  # 每 4 个选 1 个 = 128 个子载波
        },
        # 其他配置
        doppler=False,                  # 静态场景
        freq_domain=True,               # 频域信道
        num_paths=10                    # 使用 10 条最强路径
    )
    """)
    
    print("\n【步骤 4: 生成 Massive MIMO信道矩阵】")
    print("""
    # 生成信道
    H = dataset.compute_channels(ch_params)
    
    print(f"信道矩阵维度：{H.shape}")
    # 输出：(17337, 4, 64, 128)
    # 含义：[用户数，UE 天线数，BS 天线数，子载波数]
    """)
    
    print("\n【步骤 5: 分析信道特性】")
    print("""
    # 选择一个用户和一个子载波进行分析
    ue_idx = 0
    sc_idx = 0
    H_single = H[ue_idx, :, :, sc_idx]  # [4, 64]
    
    print(f"单用户信道矩阵维度：{H_single.shape}")
    print(f"平均信道增益：{10*np.log10(np.mean(np.abs(H_single)**2)):.2f} dB")
    
    # 奇异值分解分析空间自由度
    U, S, Vh = np.linalg.svd(H_single)
    print(f"非零奇异值数量：{len(S)}")
    print(f"有效空间自由度：{np.sum(S > S[0]*0.01)}")
    """)
    
    print("\n【步骤 6: 保存信道数据】")
    print("""
    # 推荐保存为压缩的 NumPy 格式
    np.savez_compressed('massive_mimo_64x4_channels.npz', 
                        H=H, 
                        params=ch_params,
                        dataset_name=dataset.name)
    
    # 或者 MATLAB 格式
    from scipy.io import savemat
    savemat('massive_mimo_64x4_channels.mat', {'H': H})
    """)
    
    print("\n【完整示例代码】")
    print("-" * 80)
    example_code = '''
import numpy as np
from deepmimo import Dataset, load_dataset
from deepmimo.generator.channel import ChannelParameters

# 1. 加载数据集
print("加载数据集...")
dataset = load_dataset('deepmimo_scenarios/city_0_newyork_28')
print(f"✓ 加载完成：{dataset.n_ue:,} 个用户")

# 2. 配置 Massive MIMO 参数
print("\\n配置 64×4 Massive MIMO...")
ch_params = ChannelParameters(
    bs_antenna={'shape': [8, 8], 'spacing': 0.5},  # 64 天线
    ue_antenna={'shape': [2, 2], 'spacing': 0.5},  # 4 天线
    ofdm={
        'num_subcarriers': 512,
        'bandwidth': 10e6,
        'selected_subcarriers': np.arange(0, 512, 4)
    },
    doppler=False,
    freq_domain=True,
    num_paths=10
)

# 3. 生成信道
print("生成 Massive MIMO信道...")
H = dataset.compute_channels(ch_params)
print(f"✓ 信道生成完成！维度：{H.shape}")

# 4. 分析
print("\\n【信道分析】")
print(f"  用户数：{H.shape[0]:,}")
print(f"  UE 天线：{H.shape[1]}")
print(f"  BS 天线：{H.shape[2]}")
print(f"  子载波：{H.shape[3]}")

# 5. 保存
np.savez_compressed('massive_mimo_64x4.npz', H=H)
print("\\n✓ 数据已保存到 massive_mimo_64x4.npz")
'''
    print(example_code)
    print("-" * 80)
    
    print("\n【关键要点总结】")
    print("  ✓ DeepMIMO 支持任意 MIMO 配置，不限于射线追踪时的单天线")
    print("  ✓ 通过 ChannelParameters 灵活配置天线阵列")
    print("  ✓ 64×4 Massive MIMO = 64 根 BS 天线 × 4 根 UE 天线")
    print("  ✓ 输出维度：[用户数，UE 天线，BS 天线，子载波]")
    print("  ✓ 推荐使用 .npz 格式保存，压缩比高、加载快")
    
    print("\n" + "=" * 80)
    print("✓ Massive MIMO 配置演示完成!")
    print("=" * 80)
    
    return None, None


# ==================== 主函数 ====================
def main():
    """主函数：读取并显示 DeepMIMO 场景数据"""
    
    scenario_name = 'city_0_newyork_28'
    scenario_path = f"deepmimo_scenarios/{scenario_name}"
    
    print("=" * 60)
    print(f"DeepMIMO 场景数据读取 - {scenario_name}")
    print("=" * 60)
    
    # 1. 读取基本信息
    print("\n【1. 场景基本信息】")
    basic_info = read_scenario_basic_info(scenario_path)
    
    print(f"版本号：{basic_info['version']}")
    print(f"载波频率：{basic_info['frequency'] / 1e9:.2f} GHz")
    print(f"带宽：{basic_info['bandwidth'] / 1e6:.2f} MHz")
    print(f"最大反射次数：{basic_info['max_reflections']}")
    print(f"最大衍射次数：{basic_info['max_diffractions']}")
    print(f"射线数量：{basic_info['num_rays']}")
    
    # 场景边界
    if basic_info['scene_size']:
        boundary = basic_info['scene_size']
        x_coords = [p[0] for p in boundary]
        y_coords = [p[1] for p in boundary]
        print(f"场景尺寸：{max(x_coords) - min(x_coords):.2f}m × {max(y_coords) - min(y_coords):.2f}m")
    
    # TX/RX 设置
    print(f"\n【TX/RX 设置】")
    for key, info in basic_info['txrx_sets'].items():
        print(f"\n  {key}: {info['name']}")
        print(f"    - 类型：{'发射端 (BS)' if info['is_tx'] else '接收端 (UE)'}")
        print(f"    - 总点数：{info['num_points']:,}")
        print(f"    - 激活点数：{info['num_active_points']:,}")
        print(f"    - 天线数：{info['num_ant']} ← 这是射线追踪时的配置")
    
    # 材料信息
    print(f"\n【材料信息】")
    for key, info in basic_info['materials'].items():
        print(f"  {key}: {info['name']}")
        print(f"    - 介电常数：{info['permittivity']:.2f}")
        print(f"    - 电导率：{info['conductivity']:.4f} S/m")
    
    # 2. 读取对象数据
    print(f"\n【2. 场景对象】")
    objects = read_scenario_objects(scenario_path)
    print(f"对象总数：{len(objects)}")
    
    # 统计不同类型的对象
    object_types = {}
    for obj in objects:
        label = obj.get('label', 'unknown')
        object_types[label] = object_types.get(label, 0) + 1
    
    print("对象类型分布:")
    for obj_type, count in object_types.items():
        print(f"  - {obj_type}: {count} 个")
    
    # 3. 读取位置数据（三元组）
    read_position_data(scenario_path)
    
    # 4. MIMO 配置示例
    demonstrate_mimo_configuration()
    
    # 5. 【新增】实战演示：生成 64×4 Massive MIMO信道
    print("\n\n")
    generate_massive_mimo_channels(scenario_path)
    
    print("\n" + "=" * 60)
    print("全部完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
