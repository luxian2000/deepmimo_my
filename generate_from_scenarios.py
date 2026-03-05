import deepmimo as dm
import numpy as np
from pathlib import Path

scenario = "city_2_chicago_28"
# Load scenario (get original ray-tracing data)
dataset = dm.load(f"/Users/luxian/GitSpace/deepmimo_my/deepmimo_scenarios/{scenario}")

# Generate channel matrices (this is the actual "generation"!)
dataset.compute_channels()

# Access and display channel information
if isinstance(dataset.channels, list):
    print(f"Number of channel matrices: {len(dataset.channels)}")
    if len(dataset.channels) > 0:
        print(f"Channel matrix shape: {dataset.channels[0].shape}")
else:
    print(f"Channel matrix shape: {dataset.channels.shape}")
# Format: [num_users, num_ue_antennas, num_bs_antennas, num_subcarriers]

# Save channel matrices to NumPy compressed format (.npz)
output_dir = Path(f"/Users/luxian/GitSpace/deepmimo_my/deepmimo_scenarios/{scenario}")
output_file = output_dir / "channels.npz"

if isinstance(dataset.channels, list):
    # Multi-TX scenario: save all channel matrices with indexed keys
    save_dict = {f"channel_{i}": ch for i, ch in enumerate(dataset.channels)}
    np.savez_compressed(output_file, **save_dict)
    print(f"✓ Channel data saved to {output_file}")
    print(f"  - Saved {len(dataset.channels)} channel matrices")
    for i, ch in enumerate(dataset.channels):
        print(f"  - channel_{i}: shape {ch.shape}, size {ch.nbytes / (1024**2):.2f} MB")
else:
    # Single-TX scenario
    np.save(output_file, dataset.channels)
    print(f"✓ Channel data saved to {output_file}")
    print(f"  - Channel matrix shape: {dataset.channels.shape}")
    print(f"  - File size: {dataset.channels.nbytes / (1024**2):.2f} MB")

# Verify saved data
print("\nVerifying saved data...")
loaded_data = np.load(output_file)
print(f"Loaded file keys: {list(loaded_data.keys())}")
if 'arr_0' in loaded_data.files or len(loaded_data.files) == 1:
    # Single array saved with .npy format
    print("✓ Verification successful: Single channel matrix")
else:
    # Multiple arrays saved with indexed keys
    for key in loaded_data.files:
        print(f"  - {key}: shape {loaded_data[key].shape}")
    print("✓ Verification successful: Multiple channel matrices")
