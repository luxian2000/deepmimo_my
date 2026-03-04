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


# ==================== 主函数 ====================
def main():
    """主函数：读取并显示 DeepMIMO 场景数据"""
    
    scenario_name = 'city_1_losangeles_28'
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
        print(f"    - 天线数：{info['num_ant']}")
    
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
    
    print("\n" + "=" * 60)
    print("数据读取完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
