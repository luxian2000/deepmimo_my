"""
使用DeepMIMO生成论文《Deep Learning for Massive MIMO CSI Feedback》中的原始信道数据集
生成DFT变换前的频域信道矩阵 H_tilde (论文式1中的形式)
"""

import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.io import savemat
import deepmimo as dm
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class DeepMIMOConfig:
    """DeepMIMO配置类，匹配论文参数"""
    
    def __init__(self, scenario='indoor'):
        self.scenario = scenario
        
        # 基本参数 - 匹配论文
        self.num_bs_ant = 32  # 基站天线数 Nt = 32
        self.num_ue_ant = 1   # 用户天线数（单天线UE）
        self.num_subcarriers = 1024  # 子载波数 Nc = 1024
        
        # 场景特定参数（匹配论文）
        if scenario == 'indoor':
            self.scene_name = 'indoor_5p3ghz'  # 室内场景 5.3GHz
            self.scene_size = [20, 20]  # 20m × 20m
            self.bandwidth = 0.1  # 100 MHz
        else:  # outdoor
            self.scene_name = 'outdoor_300mhz'  # 室外场景 300MHz
            self.scene_size = [400, 400]  # 400m × 400m
            self.bandwidth = 0.02  # 20 MHz
        
        # 天线配置 - ULA with half-wavelength spacing
        self.bs_antenna = {
            'type': 'ULA',
            'size': self.num_bs_ant,
            'spacing': 0.5  # half-wavelength
        }
        
        # OFDM配置
        self.ofdm_params = {
            'num_subcarriers': self.num_subcarriers,
            'subcarrier_spacing': 15e3,  # 15 kHz (LTE标准)
            'cyclic_prefix_length': 72
        }
        
        # 多径配置
        self.num_paths = 25  # 最大路径数
        
        # 数据集大小（论文要求）
        self.splits = {
            'train': 100000,
            'val': 30000,
            'test': 20000
        }
        
        # 用户位置配置
        total_samples = sum(self.splits.values())
        grid_size = int(np.ceil(np.sqrt(total_samples)))
        self.user_grid = {
            'num_rows': grid_size,
            'num_cols': grid_size,
            'row_range': [1, grid_size],
            'col_range': [1, grid_size]
        }


# ==================== 原始数据生成器 ====================

class DeepMIMODataGenerator:
    """DeepMIMO原始数据生成器"""
    
    def __init__(self, config):
        self.config = config
        self.raw_data = None
        self.channel_params = None
        
    def setup_channel_params(self):
        """配置信道参数"""
        ch_params = dm.ChannelParameters()
        
        # 基本配置
        ch_params.freq_domain = True  # 生成频域信道
        ch_params.scenario = self.config.scene_name
        ch_params.bandwidth = self.config.bandwidth
        
        # 天线配置
        ch_params.bs_antenna = self.config.bs_antenna
        ch_params.ue_antenna = {
            'type': 'single',
            'size': self.config.num_ue_ant
        }
        
        # OFDM配置
        ch_params.ofdm_params = self.config.ofdm_params
        
        # 多径配置
        ch_params.num_paths = self.config.num_paths
        
        # 用户位置配置
        ch_params.user_grid = self.config.user_grid
        
        # 场景尺寸
        ch_params.scene_size = self.config.scene_size
        
        return ch_params
    
    def generate_raw_channel(self):
        """
        生成原始频域信道矩阵 H_tilde
        返回格式: [num_users, num_rx_ant, num_tx_ant, num_subcarriers]
        论文中的 H_tilde 维度: [Nc × Nt] 对于每个用户
        """
        print(f"\n正在生成 {self.config.scenario} 场景的原始信道数据...")
        print(f"配置参数:")
        print(f"  - 基站天线数 (Nt): {self.config.num_bs_ant}")
        print(f"  - 子载波数 (Nc): {self.config.num_subcarriers}")
        print(f"  - 总样本数: {sum(self.config.splits.values())}")
        print(f"  - 带宽: {self.config.bandwidth*1000} MHz")
        print(f"  - 场景尺寸: {self.config.scene_size[0]}m × {self.config.scene_size[1]}m")
        
        # 配置信道参数
        self.channel_params = self.setup_channel_params()
        
        try:
            # 尝试下载并加载场景
            print(f"加载场景: {self.config.scene_name}")
            dataset = dm.load(self.config.scene_name)
            
            # 计算信道
            print("计算信道响应...")
            dataset.compute_channels(self.channel_params)
            
            # 获取原始频域信道
            # H_freq shape: [用户数, 接收天线数, 发射天线数, 子载波数]
            H_raw = dataset.channel
            
            print(f"原始数据维度: {H_raw.shape}")
            
            # 存储元数据（路径信息等）
            metadata = {
                'paths': dataset.paths if hasattr(dataset, 'paths') else None,
                'user_positions': dataset.user_positions if hasattr(dataset, 'user_positions') else None
            }
            
            return H_raw, metadata
            
        except Exception as e:
            print(f"DeepMIMO直接加载失败: {e}")
            print("尝试使用合成数据生成...")
            return self._generate_synthetic_channel()
    
    def _generate_synthetic_channel(self):
        """
        当DeepMIMO不可用时，生成合成信道数据
        基于COST 2100模型的简化版本
        """
        print("生成合成COST 2100类信道数据...")
        
        total_samples = sum(self.config.splits.values())
        Nt = self.config.num_bs_ant
        Nc = self.config.num_subcarriers
        
        # 初始化信道矩阵 [样本数, 1, Nt, Nc]
        H_synthetic = np.zeros((total_samples, 1, Nt, Nc), dtype=complex)
        
        for i in range(total_samples):
            if i % 10000 == 0:
                print(f"  生成样本 {i}/{total_samples}")
            
            # 随机生成路径参数
            num_clusters = np.random.randint(3, 8)  # 3-7个簇
            num_rays_per_cluster = np.random.randint(10, 21)  # 10-20条射线/簇
            
            # 初始化当前样本的信道
            H_sample = np.zeros((Nt, Nc), dtype=complex)
            
            for _ in range(num_clusters):
                # 簇参数
                cluster_delay = np.random.uniform(0, 300e-9)  # 0-300ns 延迟
                cluster_power = np.random.exponential(1.0)  # 簇功率
                cluster_aoa = np.random.uniform(-60, 60)  # 到达角度（度）
                
                for _ in range(num_rays_per_cluster):
                    # 射线参数
                    ray_delay = cluster_delay + np.random.uniform(-10e-9, 10e-9)
                    ray_power = cluster_power * np.random.exponential(0.1)
                    ray_aoa = cluster_aoa + np.random.uniform(-5, 5)
                    ray_phase = np.random.uniform(0, 2*np.pi)
                    
                    # 计算天线响应（ULA）
                    antenna_response = np.exp(1j * 2 * np.pi * 0.5 * np.arange(Nt) * np.sin(np.deg2rad(ray_aoa)))
                    
                    # 计算频域响应
                    freq_response = np.exp(-1j * 2 * np.pi * np.arange(Nc) * ray_delay * 15e3)
                    
                    # 组合信道
                    ray_channel = np.sqrt(ray_power) * np.exp(1j * ray_phase) * np.outer(antenna_response, freq_response)
                    H_sample += ray_channel
            
            # 归一化
            H_sample = H_sample / np.sqrt(np.mean(np.abs(H_sample)**2))
            H_synthetic[i, 0, :, :] = H_sample
        
        metadata = {
            'type': 'synthetic_cost2100_like',
            'num_clusters': num_clusters,
            'num_rays': num_rays_per_cluster
        }
        
        return H_synthetic, metadata
    
    def split_dataset(self, H_raw):
        """
        将数据集分割为训练、验证、测试集
        
        参数:
            H_raw: 原始信道数据 [总样本数, 1, Nt, Nc]
        
        返回:
            分割后的数据集字典
        """
        total_samples = H_raw.shape[0]
        splits = self.config.splits
        
        # 验证总数匹配
        expected_total = sum(splits.values())
        assert total_samples >= expected_total, f"样本数不足: {total_samples} < {expected_total}"
        
        # 随机打乱
        indices = np.random.permutation(total_samples)
        H_shuffled = H_raw[indices]
        
        # 分割
        dataset = {}
        start = 0
        for split_name, split_size in splits.items():
            end = start + split_size
            dataset[split_name] = H_shuffled[start:end]
            start = end
        
        return dataset
    
    def save_dataset(self, dataset, metadata, output_dir):
        """
        保存数据集到文件
        
        保存格式:
            - numpy格式: 便于Python加载
            - mat格式: 便于MATLAB加载（论文中常用）
        """
        os.makedirs(output_dir, exist_ok=True)
        
        scenario = self.config.scenario
        
        # 保存每个分割
        for split_name, data in dataset.items():
            # 保存为numpy格式
            np_file = os.path.join(output_dir, f"{scenario}_H_tilde_{split_name}.npy")
            np.save(np_file, data.astype(np.complex64))
            print(f"保存: {np_file} - 维度: {data.shape}")
            
            # 保存为mat格式（便于MATLAB使用）
            mat_file = os.path.join(output_dir, f"{scenario}_H_tilde_{split_name}.mat")
            savemat(mat_file, {f'H_tilde_{split_name}': data})
            print(f"保存: {mat_file}")
        
        # 保存元数据
        metadata_file = os.path.join(output_dir, f"{scenario}_metadata.npy")
        np.save(metadata_file, metadata)
        print(f"保存元数据: {metadata_file}")
        
        # 保存配置信息
        config_file = os.path.join(output_dir, f"{scenario}_config.txt")
        with open(config_file, 'w') as f:
            f.write("DeepMIMO Configuration for CSI Feedback Paper\n")
            f.write("="*50 + "\n")
            f.write(f"Scenario: {scenario}\n")
            f.write(f"BS Antennas (Nt): {self.config.num_bs_ant}\n")
            f.write(f"Subcarriers (Nc): {self.config.num_subcarriers}\n")
            f.write(f"Training samples: {self.config.splits['train']}\n")
            f.write(f"Validation samples: {self.config.splits['val']}\n")
            f.write(f"Test samples: {self.config.splits['test']}\n")
            f.write(f"Bandwidth: {self.config.bandwidth*1000} MHz\n")
            f.write(f"Scene size: {self.config.scene_size}\n")
            f.write("="*50 + "\n")
        print(f"保存配置: {config_file}")


# ==================== 可视化函数 ====================

def visualize_raw_channel(H_raw, scenario, save_path=None):
    """
    可视化原始频域信道
    
    参数:
        H_raw: 原始信道 [样本数, 1, Nt, Nc]
        scenario: 场景名称
        save_path: 保存路径
    """
    # 选择一个样本
    sample_idx = 0
    H_sample = H_raw[sample_idx, 0, :, :]  # [Nt, Nc]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 幅度谱（空间-频率域）
    im1 = axes[0, 0].imshow(np.abs(H_sample), aspect='auto', cmap='viridis')
    axes[0, 0].set_title(f'{scenario} - Channel Magnitude (Spatial-Frequency Domain)')
    axes[0, 0].set_xlabel('Subcarrier Index')
    axes[0, 0].set_ylabel('Antenna Index')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. 相位谱
    im2 = axes[0, 1].imshow(np.angle(H_sample), aspect='auto', cmap='hsv', vmin=-np.pi, vmax=np.pi)
    axes[0, 1].set_title(f'{scenario} - Channel Phase (Spatial-Frequency Domain)')
    axes[0, 1].set_xlabel('Subcarrier Index')
    axes[0, 1].set_ylabel('Antenna Index')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 3. 空间相关性（天线域）
    R_space = H_sample @ H_sample.conj().T
    im3 = axes[1, 0].imshow(np.abs(R_space), aspect='auto', cmap='hot')
    axes[1, 0].set_title(f'{scenario} - Spatial Correlation Matrix')
    axes[1, 0].set_xlabel('Antenna Index')
    axes[1, 0].set_ylabel('Antenna Index')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # 4. 频率相关性（频域）
    R_freq = H_sample.conj().T @ H_sample
    im4 = axes[1, 1].imshow(np.abs(R_freq), aspect='auto', cmap='hot')
    axes[1, 1].set_title(f'{scenario} - Frequency Correlation Matrix')
    axes[1, 1].set_xlabel('Subcarrier Index')
    axes[1, 1].set_ylabel('Subcarrier Index')
    plt.colorbar(im4, ax=axes[1, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化保存至: {save_path}")
    
    plt.show()


def analyze_channel_statistics(H_raw, scenario):
    """
    分析信道统计特性
    """
    # 重塑数据以便分析
    H_flat = H_raw.reshape(-1, H_raw.shape[-2] * H_raw.shape[-1])
    
    stats = {
        'scenario': scenario,
        'mean_magnitude': np.mean(np.abs(H_raw)),
        'std_magnitude': np.std(np.abs(H_raw)),
        'mean_power': np.mean(np.abs(H_raw)**2),
        'max_magnitude': np.max(np.abs(H_raw)),
        'min_magnitude': np.min(np.abs(H_raw)),
        'condition_number': np.linalg.cond(H_raw[0, 0, :, :]),
        'sparsity_ratio': np.mean(np.abs(H_raw) < 0.1 * np.max(np.abs(H_raw)))
    }
    
    print(f"\n{scenario} 场景信道统计:")
    print(f"  平均幅度: {stats['mean_magnitude']:.4f}")
    print(f"  幅度标准差: {stats['std_magnitude']:.4f}")
    print(f"  平均功率: {stats['mean_power']:.4f}")
    print(f"  最大幅度: {stats['max_magnitude']:.4f}")
    print(f"  最小幅度: {stats['min_magnitude']:.4f}")
    print(f"  条件数: {stats['condition_number']:.2f}")
    print(f"  稀疏度 (阈值0.1*max): {stats['sparsity_ratio']*100:.2f}%")
    
    return stats


# ==================== 主函数 ====================

def main():
    """主函数：生成室内和室外场景的原始信道数据"""
    
    # 创建输出目录
    output_dir = './deepmimo_raw_data'
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成室内场景数据
    print("\n" + "="*60)
    print("生成室内场景原始信道数据")
    print("="*60)
    
    indoor_config = DeepMIMOConfig(scenario='indoor')
    indoor_generator = DeepMIMODataGenerator(indoor_config)
    
    # 生成原始信道
    H_raw_indoor, metadata_indoor = indoor_generator.generate_raw_channel()
    
    # 分割数据集
    indoor_dataset = indoor_generator.split_dataset(H_raw_indoor)
    
    # 保存数据集
    indoor_generator.save_dataset(indoor_dataset, metadata_indoor, 
                                  os.path.join(output_dir, 'indoor'))
    
    # 可视化室内样本
    visualize_raw_channel(H_raw_indoor[:1], 'Indoor', 
                         os.path.join(output_dir, 'indoor', 'indoor_raw_channel.png'))
    
    # 统计分析
    indoor_stats = analyze_channel_statistics(H_raw_indoor[:1000], 'Indoor')
    
    # 生成室外场景数据
    print("\n" + "="*60)
    print("生成室外场景原始信道数据")
    print("="*60)
    
    outdoor_config = DeepMIMOConfig(scenario='outdoor')
    outdoor_generator = DeepMIMODataGenerator(outdoor_config)
    
    # 生成原始信道
    H_raw_outdoor, metadata_outdoor = outdoor_generator.generate_raw_channel()
    
    # 分割数据集
    outdoor_dataset = outdoor_generator.split_dataset(H_raw_outdoor)
    
    # 保存数据集
    outdoor_generator.save_dataset(outdoor_dataset, metadata_outdoor,
                                  os.path.join(output_dir, 'outdoor'))
    
    # 可视化室外样本
    visualize_raw_channel(H_raw_outdoor[:1], 'Outdoor',
                         os.path.join(output_dir, 'outdoor', 'outdoor_raw_channel.png'))
    
    # 统计分析
    outdoor_stats = analyze_channel_statistics(H_raw_outdoor[:1000], 'Outdoor')
    
    # 生成数据加载示例代码
    generate_loading_example(output_dir)
    
    print("\n" + "="*60)
    print("数据生成完成!")
    print(f"输出目录: {os.path.abspath(output_dir)}")
    print("="*60)


def generate_loading_example(output_dir):
    """
    生成数据加载示例代码
    """
    example_code = '''
# ==================== 数据加载示例 ====================
import numpy as np
import matplotlib.pyplot as plt

# 加载室内训练数据
indoor_train = np.load('./deepmimo_raw_data/indoor/indoor_H_tilde_train.npy')
print(f"室内训练数据维度: {indoor_train.shape}")
# 维度: [100000, 1, 32, 1024] - [样本数, 接收天线, 发射天线, 子载波]

# 加载室外测试数据
outdoor_test = np.load('./deepmimo_raw_data/outdoor/outdoor_H_tilde_test.npy')
print(f"室外测试数据维度: {outdoor_test.shape}")

# 查看一个样本
sample = indoor_train[0, 0, :, :]  # [32, 1024]

# 应用2D DFT变换到角度-延迟域（论文式2）
def transform_to_angular_delay(H_freq):
    """将频域信道变换到角度-延迟域"""
    Nt = H_freq.shape[0]
    Nc_full = H_freq.shape[1]
    Nc = 32  # 保留的延迟域采样数
    
    # 角度域DFT
    F_a = np.fft.fft(np.eye(Nt)) / np.sqrt(Nt)
    H_angle = H_freq @ F_a.T.conj()
    
    # 延迟域DFT
    F_d = np.fft.fft(np.eye(Nc_full)) / np.sqrt(Nc_full)
    H_angle_delay_full = F_d @ H_angle.T
    
    # 截断
    H_angle_delay = H_angle_delay_full[:Nc, :]
    
    return H_angle_delay

# 变换示例
H_ad = transform_to_angular_delay(sample)
print(f"角度-延迟域维度: {H_ad.shape}")  # [32, 32]

# 可视化
plt.figure(figsize=(10, 4))
plt.subplot(121)
plt.imshow(np.abs(sample), aspect='auto')
plt.title('原始频域信道')
plt.xlabel('子载波')
plt.ylabel('天线')
plt.colorbar()

plt.subplot(122)
plt.imshow(np.abs(H_ad), aspect='auto')
plt.title('角度-延迟域信道')
plt.xlabel('角度')
plt.ylabel('延迟')
plt.colorbar()
plt.tight_layout()
plt.show()
'''
    
    example_file = os.path.join(output_dir, 'load_data_example.py')
    with open(example_file, 'w') as f:
        f.write(example_code)
    print(f"示例代码保存至: {example_file}")


if __name__ == "__main__":
    main()