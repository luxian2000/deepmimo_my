#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate 32×1 MIMO Channel with ULA Antenna Array for BS1

This script generates a Massive MIMO channel matrix for the first base station using:
- 32-element Uniform Linear Array (ULA) at BS
- Single antenna at UE
- 1024 subcarriers (wideband OFDM)

Usage:
    python generate_32x1_ula.py
"""

import numpy as np
import sys
from pathlib import Path

# Add DeepMIMO to path
sys.path.insert(0, '/Users/luxian/GitSpace/DeepMIMO')


def load_scenario(scenario_path: str):
    """Load scenario data."""
    print("="*80)
    print("Loading Scenario Data")
    print("="*80)
    
    from deepmimo.datasets.load import load
    
    scenario_name = Path(scenario_path).name
    print(f"\nScenario: {scenario_name}")
    
    # Load dataset
    dataset = load(scenario_name)
    
    # Handle multi-TX datasets
    if isinstance(dataset, list):
        print(f"✓ Loaded {len(dataset)} TX-RX datasets")
        for i, ds in enumerate(dataset):
            print(f"  Dataset {i+1}: {ds.n_ue} receivers")
        # Use first dataset for BS1
        dataset = dataset[0]
        print(f"\nUsing first dataset for BS1 channel generation")
    
    print(f"✓ Loaded {len(dataset.rx_pos)} receiver positions")
    
    return dataset


def configure_32x1_ula() -> dict:
    """Configure 32×1 MIMO with ULA antenna array."""
    from deepmimo.generator.channel import ChannelParameters
    
    print("\n" + "="*80)
    print("Configuring 32×1 ULA MIMO Parameters")
    print("="*80)
    
    ch_params = ChannelParameters(
        # BS: 32 antennas (ULA - Uniform Linear Array)
        bs_antenna={
            'shape': [32, 1],     # 32×1 = 32 element ULA
            'spacing': 0.5,       # Half-wavelength spacing
            'rotation': [0, 0, 0],
            'radiation_pattern': 'isotropic'
        },
        # UE: Single antenna
        ue_antenna={
            'shape': [1, 1],      # 1×1 = single antenna
            'spacing': 0.5,
            'rotation': [0, 0, 0],
            'radiation_pattern': 'isotropic'
        },
        # OFDM with 1024 subcarriers (but limited by ray-tracing data to 512)
        ofdm={
            'num_subcarriers': 1024,           # Target: 1024 subcarriers
            'bandwidth': 100e6,                # 100 MHz bandwidth
            'selected_subcarriers': np.arange(0, 512, 1),  # Max 512 (limited by RT data)
        },
        doppler=False,          # Static scenario
        freq_domain=True,       # Frequency domain channel
        num_paths=10,           # Use 10 strongest paths
    )
    
    print(f"\nAntenna Configuration:")
    print(f"  BS: {ch_params.bs_antenna['shape'][0]}×{ch_params.bs_antenna['shape'][1]} ULA = {np.prod(ch_params.bs_antenna['shape'])} antennas")
    print(f"  UE: {ch_params.ue_antenna['shape'][0]}×{ch_params.ue_antenna['shape'][1]} = {np.prod(ch_params.ue_antenna['shape'])} antenna (SISO per UE)")
    print(f"  Bandwidth: {ch_params.ofdm['bandwidth']/1e6:.0f} MHz")
    print(f"  Subcarriers: {len(ch_params.ofdm['selected_subcarriers'])} (max 512 limited by ray-tracing data)")
    print(f"  Note: Ray-tracing data supports max 512 frequency points")
    print(f"  Subcarrier spacing: {ch_params.ofdm['bandwidth']/ch_params.ofdm['num_subcarriers']/1e3:.1f} kHz")
    
    return ch_params


def generate_channel_bs1(dataset, ch_params) -> np.ndarray:
    """Generate MIMO channel for BS1."""
    print("\n" + "="*80)
    print("Generating 32×1 ULA Channel (BS1)")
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
        
        # Select BS1
        H_bs1 = H_list[0]
        print(f"\n  Selected BS1 channel:")
        print(f"    Shape: {H_bs1.shape}")
        print(f"    Dimensions: [users={H_bs1.shape[0]:,}, UE_ant={H_bs1.shape[1]}, BS_ant={H_bs1.shape[2]}, SC={H_bs1.shape[3]}]")
        
        return H_bs1
    else:
        print(f"✓ Generated single channel matrix in {elapsed:.2f}s")
        print(f"  Shape: {H_list.shape}")
        return H_list


def analyze_channel(H: np.ndarray) -> None:
    """Analyze channel properties."""
    print("\n" + "="*80)
    print("Channel Analysis")
    print("="*80)
    
    # Basic stats
    print(f"\nDimensions: {H.shape}")
    print(f"  Users: {H.shape[0]:,}")
    print(f"  UE antennas: {H.shape[1]}")
    print(f"  BS antennas: {H.shape[2]}")
    print(f"  Subcarriers: {H.shape[3]}")
    
    # Single user analysis across all subcarriers
    ue_idx = 0
    H_user = H[ue_idx, 0, :, :]  # [64, 128] - single UE ant, 32 BS ant, all SCs
    
    print(f"\nSingle User Channel (UE#{ue_idx}):")
    print(f"  Shape: {H_user.shape}")
    
    # Power statistics
    power_per_sc = np.mean(np.abs(H_user)**2, axis=0)  # Average over BS antennas
    power_db = 10 * np.log10(power_per_sc + 1e-12)
    
    print(f"  Power statistics across subcarriers:")
    print(f"    Mean: {power_db.mean():.2f} dB")
    print(f"    Std:  {power_db.std():.2f} dB")
    print(f"    Min:  {power_db.min():.2f} dB")
    print(f"    Max:  {power_db.max():.2f} dB")
    
    # Frequency selectivity
    print(f"\nFrequency Selectivity:")
    coherence_bandwidth_idx = np.where(np.abs(np.correlate(power_per_sc, power_per_sc, 'full')) < 0.5 * np.max(np.abs(np.correlate(power_per_sc, power_per_sc, 'full'))))[0]
    if len(coherence_bandwidth_idx) > 0:
        coh_bw_est = len(coherence_bandwidth_idx) * (100e6 / 1024) / 1e6
        print(f"    Estimated coherence bandwidth: ~{coh_bw_est:.2f} MHz")
    
    # Spatial characteristics (per subcarrier)
    sc_idx = 256  # Center subcarrier (0-511 range)
    H_spatial = H[ue_idx, 0, :, sc_idx]  # [32,] - BS array response
    
    print(f"\nSpatial Characteristics (SC#{sc_idx}):")
    print(f"  BS array response shape: {H_spatial.shape}")
    print(f"  Max element: {np.abs(H_spatial).max():.6f}")
    print(f"  Min element: {np.abs(H_spatial).min():.6f}")
    
    # Multi-user statistics
    gains_db = 10 * np.log10(np.mean(np.abs(H)**2, axis=(1, 2, 3)) + 1e-12)
    print(f"\nMulti-User Gain Statistics:")
    print(f"  Mean: {gains_db.mean():.2f} dB")
    print(f"  Std:  {gains_db.std():.2f} dB")
    print(f"  Min:  {gains_db.min():.2f} dB")
    print(f"  Max:  {gains_db.max():.2f} dB")
    
    # Sparsity
    nonzero_ratio = np.count_nonzero(H) / H.size * 100
    print(f"\nSparsity:")
    print(f"  Non-zero elements: {nonzero_ratio:.2f}%")


def save_channel(H: np.ndarray, output_file: str, metadata: dict = None) -> None:
    """Save channel to NPZ format."""
    print("\n" + "="*80)
    print("Saving Channel Data")
    print("="*80)
    
    save_dict = {'H': H}
    if metadata:
        save_dict.update(metadata)
    
    np.savez_compressed(output_file, **save_dict)
    
    size_mb = Path(output_file).stat().st_size / (1024*1024)
    print(f"\n✓ Saved to: {output_file}")
    print(f"  File size: {size_mb:.2f} MB ({size_mb/1024:.2f} GB)")
    print(f"  Format: Compressed NumPy (.npz)")


def main():
    """Main function."""
    scenario_path = 'deepmimo_scenarios/city_0_newyork_28'
    output_file = f'{scenario_path}/channels_32x1_ula_1024sc.npz'
    
    print("\n" + "="*80)
    print("32×1 ULA Massive MIMO Channel Generation (BS1)")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Scenario: {scenario_path}")
    print(f"  BS Antennas: 32 (ULA)")
    print(f"  UE Antennas: 1 (Single)")
    print(f"  Subcarriers: 512 (max supported by ray-tracing data)")
    print(f"  Bandwidth: 100 MHz")
    print(f"\nOutput: {output_file}")
    
    try:
        # Step 1: Load scenario
        dataset = load_scenario(scenario_path)
        
        # Step 2: Configure MIMO
        ch_params = configure_32x1_ula()
        
        # Step 3: Generate channel
        H = generate_channel_bs1(dataset, ch_params)
        
        # Validate dimensions
        assert H.shape[1] == 1, f"Expected 1 UE antenna, got {H.shape[1]}"
        assert H.shape[2] == 32, f"Expected 32 BS antennas, got {H.shape[2]}"
        assert H.shape[3] == 512, f"Expected 512 subcarriers (limited by RT data), got {H.shape[3]}"
        print(f"\n✓ Dimension validation passed!")
        
        # Step 4: Analyze
        analyze_channel(H)
        
        # Step 5: Save
        metadata = {
            'scenario': 'city_0_newyork_28',
            'bs_index': 0,
            'bs_name': 'BS1',
            'config': '32x1_ULA',
            'frequency': 28e9,
            'bandwidth': 100e6,
            'antenna_type': 'ULA',
            'num_subcarriers': 1024,
        }
        save_channel(H, output_file, metadata)
        
        # Summary
        print("\n" + "="*80)
        print("SUCCESS!")
        print("="*80)
        print(f"\nGenerated 32×1 ULA Massive MIMO channel for BS1")
        print(f"File: {output_file}")
        print(f"Shape: {H.shape}")
        print(f"\nUsage example:")
        print(f"  ```python")
        print(f"  import numpy as np")
        print(f"  data = np.load('{output_file}')")
        print(f"  H = data['H']  # Shape: {H.shape}")
        print(f"  # Access single user's channel")
        print(f"  h_user = H[0, 0, :, :]  # Shape: (32, 1024)")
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
        print(f"\n✓ 32×1 ULA MIMO channel generation complete!")
    else:
        print(f"\n✗ Generation failed")
