"""
Test script to regenerate a few cluster plots with updated layout.
"""
import sys
sys.path.insert(0, '/orcd/home/002/yibei/prettymouth/script')

from pathlib import Path
import os
from dotenv import load_dotenv
import json

# Import the plotting function
from script.utils.pattern_cluster import *
exec(open('/orcd/home/002/yibei/prettymouth/script/07_RR_individual_states.py').read())

# Setup paths
load_dotenv()
scratch_dir = os.getenv("SCRATCH_DIR")
base_dir = Path(scratch_dir) / "output_RR"

# Cluster analysis directory - using threshold 0.80
threshold_str = '080'
cluster_dir = base_dir / "06_state_pattern_cluster" / f"th_{threshold_str}"
cluster_info_path = cluster_dir / "cluster_info.json"

# Output directory for this analysis
output_dir = base_dir / "07_RR_individual_states" / f"th_{threshold_str}"
output_dir.mkdir(parents=True, exist_ok=True)

# Test with just clusters 1, 2, and 6
test_clusters = [1, 2, 6]

print(f"Regenerating plots for test clusters: {test_clusters}")
print("="*80)

for cluster_id in test_clusters:
    print(f"\n{'='*80}")
    print(f"Processing Cluster {cluster_id}")
    print(f"{'='*80}")

    try:
        df, patterns, sig_features = plot_cluster_states(
            cluster_id=cluster_id,
            cluster_info_path=cluster_info_path,
            base_dir=base_dir,
            output_dir=output_dir,
            threshold_str=threshold_str
        )
        print(f"✓ Successfully regenerated cluster {cluster_id}")
    except Exception as e:
        print(f"✗ Error processing cluster {cluster_id}: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("Test complete! Check the plots to verify the new layout.")
print("="*80)
