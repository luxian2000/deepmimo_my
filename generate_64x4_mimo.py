#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate 64×4 Massive MIMO Channel for First Base Station

This script loads existing ray-tracing data and generates a 64×4 
Massive MIMO channel matrix for the first base station (BS1).

Usage:
    python generate_64x4_mimo.py
"""

import numpy as np
import sys
from pathlib import Path

# Add DeepMIMO to path
sys.path.insert(0, '/Users/luxian/GitSpace/DeepMIMO')


def load_existing_channels(scenario_path: str) -> tuple:
    """
    Load existing channel data and scenario parameters.
    
    Args:
        scenario_path: Path to scenario directory
        
    Returns:
        Tuple of (dataset object, existing channels dict)
    """
    print("="*80)
    print("Loading Existing Channel Data")
    print("="*80)
    
    from deepmimo.datasets.load import load
    
    scenario_name = Path(scenario_path).name
    print(f"\nScenario: {scenario_name}")
    
    # Load dataset (ray-tracing data)
    dataset = load(scenario_name)
    
    # Handle multi-TX datasets
    if isinstance(dataset, list):
        print(f"✓ Loaded {len(dataset)} TX-RX datasets")
        for i, ds in enumerate(dataset):
            print(f"  Dataset {i+1}: {ds.n_ue} receivers")
        # Use first dataset for channel generation
        dataset = dataset[0]
        print(f"\nUsing first dataset for MIMO generation")
    
    print(f"✓ Loaded {len(dataset.rx_pos)} receiver positions")
    if hasattr(dataset.tx_pos, 'shape'):
        print(f"  TX positions: {dataset.tx_pos.shape}")
    else:
        print(f"  TX positions: {len(dataset.tx_pos)} transmitters")
    
    # Load existing channels
    channels_file = Path(scenario_path) / 'channels.npz'
    if not channels_file.exists():
        raise FileNotFoundError(f"Channel file not found: {channels_file}")
    
    print(f"\nLoading existing channels from: {channels_file}")
    data = np.load(channels_file, allow_pickle=True)
    
    print(f"  Found {len(data.files)} channel sets:")
    for key in data.files:
        ch = data[key]
        print(f"    - {key}: shape={ch.shape}, dtype={ch.dtype}")
    
    return dataset, data


def configure_64x4_mimo() -> dict:
    """Configure 64×4 Massive MIMO parameters."""
    from deepmimo.generator.channel import ChannelParameters
    
    print("\n" + "="*80)
    print("Configuring 64×4 Massive MIMO Parameters")
    print("="*80)
    
    ch_params = ChannelParameters(
        # BS: 64 antennas (8×8 UPA)
        bs_antenna={
            'shape': [8, 8],
            'spacing': 0.5,
            'rotation': [0, 0, 0],
            'radiation_pattern': 'isotropic'
        },
        # UE: 4 antennas (2×2 UPA)
        ue_antenna={
            'shape': [2, 2],
            'spacing': 0.5,
            'rotation': [0, 0, 0],
            'radiation_pattern': 'isotropic'
        },
        # OFDM
        ofdm={
            'num_subcarriers': 512,
            'bandwidth': 10e6,
            'selected_subcarriers': np.arange(0, 512, 4),  # 128 subcarriers
        },
        doppler=False,
        freq_domain=True,
        num_paths=10,  # Use 10 strongest paths
    )
    
    print(f"\nAntenna Configuration:")
    print(f"  BS: {ch_params.bs_antenna['shape'][0]}×{ch_params.bs_antenna['shape'][1]} UPA = {np.prod(ch_params.bs_antenna['shape'])} antennas")
    print(f"  UE: {ch_params.ue_antenna['shape'][0]}×{ch_params.ue_antenna['shape'][1]} UPA = {np.prod(ch_params.ue_antenna['shape'])} antennas")
    print(f"  Subcarriers: {len(ch_params.ofdm['selected_subcarriers'])} (from {ch_params.ofdm['num_subcarriers']})")
    
    return ch_params


def generate_mimo_for_bs1(dataset, ch_params) -> np.ndarray:
    """
    Generate 64×4 MIMO channel for first base station.
    
    Args:
        dataset: Loaded dataset
        ch_params: Channel parameters
        
    Returns:
        MIMO channel matrix H with shape [n_users, 4, 64, 128]
    """
    print("\n" + "="*80)
    print("Generating 64×4 Massive MIMO Channel (BS1)")
    print("="*80)
    
    import time
    start = time.time()
    
    # Generate channels
    print("\nComputing MIMO channels...")
    H_list = dataset.compute_channels(ch_params)
    
    elapsed = time.time() - start
    
    # Handle results
    if isinstance(H_list, list):
        print(f"✓ Generated {len(H_list)} channel matrices (multiple TX sets)")
        print(f"  Time: {elapsed:.2f}s")
        
        # Select first BS (BS1)
        H_bs1 = H_list[0]
        print(f"\n  Selected BS1 channel:")
        print(f"    Shape: {H_bs1.shape}")
        print(f"    Dimensions: [users={H_bs1.shape[0]:,}, UE_ant={H_bs1.shape[1]}, BS_ant={H_bs1.shape[2]}, SC={H_bs1.shape[3]}]")
        
        return H_bs1
    else:
        print(f"✓ Generated single channel matrix in {elapsed:.2f}s")
        print(f"  Shape: {H_list.shape}")
        return H_list


def analyze_mimo_channel(H: np.ndarray) -> None:
    """Analyze MIMO channel properties."""
    print("\n" + "="*80)
    print("Channel Analysis")
    print("="*80)
    
    # Basic stats
    print(f"\nDimensions: {H.shape}")
    print(f"  Users: {H.shape[0]:,}")
    print(f"  UE antennas: {H.shape[1]}")
    print(f"  BS antennas: {H.shape[2]}")
    print(f"  Subcarriers: {H.shape[3]}")
    
    # Single user/single SC analysis
    ue_idx, sc_idx = 0, 0
    H_single = H[ue_idx, :, :, sc_idx]  # [4, 64]
    
    print(f"\nSingle User Channel Matrix (UE#{ue_idx}, SC#{sc_idx}):")
    print(f"  Shape: {H_single.shape}")
    print(f"  Avg power: {10*np.log10(np.mean(np.abs(H_single)**2)):.2f} dB")
    print(f"  Max element: {np.abs(H_single).max():.6f}")
    print(f"  Min element: {np.abs(H_single).min():.6f}")
    
    # SVD analysis
    if np.linalg.matrix_rank(H_single) > 0:
        U, S, Vh = np.linalg.svd(H_single)
        
        print(f"\nSVD Analysis:")
        print(f"  Singular values (top 4): {S[:4]}")
        print(f"  Condition number: {S[0]/S[-1]:.2f}")
        
        eff_rank = np.sum(S > S[0]*0.01)
        print(f"  Effective DoF: {eff_rank} spatial streams")
    
    # Multi-user statistics
    gains_db = 10 * np.log10(np.mean(np.abs(H)**2, axis=(1, 2, 3)))
    print(f"\nMulti-User Gain Statistics:")
    print(f"  Mean: {gains_db.mean():.2f} dB")
    print(f"  Std:  {gains_db.std():.2f} dB")
    print(f"  Min:  {gains_db.min():.2f} dB")
    print(f"  Max:  {gains_db.max():.2f} dB")


def save_mimo_channel(H: np.ndarray, output_file: str, metadata: dict = None) -> None:
    """Save MIMO channel to compressed NPZ format."""
    print("\n" + "="*80)
    print("Saving Channel Data")
    print("="*80)
    
    save_dict = {'H': H}
    if metadata:
        save_dict.update(metadata)
    
    np.savez_compressed(output_file, **save_dict)
    
    size_mb = Path(output_file).stat().st_size / (1024*1024)
    print(f"\n✓ Saved to: {output_file}")
    print(f"  File size: {size_mb:.2f} MB")
    print(f"  Format: Compressed NumPy (.npz)")


def main():
    """Main function."""
    scenario_path = 'deepmimo_scenarios/city_0_newyork_28'
    output_file = f'{scenario_path}/channels_64x4_bs1.npz'
    
    print("\n" + "="*80)
    print("64×4 Massive MIMO Channel Generation for BS1")
    print("="*80)
    print(f"\nInput:  {scenario_path}/channels.npz")
    print(f"Output: {output_file}")
    
    try:
        # Step 1: Load existing data
        dataset, old_data = load_existing_channels(scenario_path)
        
        # Step 2: Configure MIMO
        ch_params = configure_64x4_mimo()
        
        # Step 3: Generate MIMO channel
        H = generate_mimo_for_bs1(dataset, ch_params)
        
        # Validate dimensions
        assert H.shape[1] == 4, f"Expected 4 UE antennas, got {H.shape[1]}"
        assert H.shape[2] == 64, f"Expected 64 BS antennas, got {H.shape[2]}"
        print(f"\n✓ Dimension validation passed!")
        
        # Step 4: Analyze
        analyze_mimo_channel(H)
        
        # Step 5: Save
        metadata = {
            'scenario': 'city_0_newyork_28',
            'bs_index': 0,
            'bs_name': 'BS1',
            'config': '64x4',
            'frequency': 28e9,
        }
        save_mimo_channel(H, output_file, metadata)
        
        # Summary
        print("\n" + "="*80)
        print("SUCCESS!")
        print("="*80)
        print(f"\nGenerated 64×4 Massive MIMO channel for BS1")
        print(f"File: {output_file}")
        print(f"Shape: {H.shape}")
        print(f"\nUsage example:")
        print(f"  ```python")
        print(f"  import numpy as np")
        print(f"  data = np.load('{output_file}')")
        print(f"  H = data['H']  # Shape: {H.shape}")
        print(f"  bs_name = data['bs_name'].item()  # 'BS1'")
        print(f"  ```")
        
        return H
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    H = main()
    if H is not None:
        print(f"\n✓ 64×4 MIMO channel generation complete!")
    else:
        print(f"\n✗ Generation failed")
