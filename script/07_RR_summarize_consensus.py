"""
Summarize consensus comparison results across all clusters.
"""
import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Setup paths
scratch_dir = os.getenv("SCRATCH_DIR")
base_dir = Path(scratch_dir) / "output_RR"
threshold_str = '080'
input_dir = base_dir / "07_RR_individual_states" / f"th_{threshold_str}"

# Find all consensus comparison CSVs
csv_files = sorted(input_dir.glob("cluster*_consensus_comparison.csv"))

print(f"Found {len(csv_files)} consensus comparison files")
print("="*80)

# Track mismatches
mismatches = []
perfect_matches = []

for csv_file in csv_files:
    # Extract cluster ID from filename
    cluster_id = int(csv_file.stem.replace('cluster', '').replace('_consensus_comparison', ''))

    # Load CSV
    df = pd.read_csv(csv_file)

    # Check for mismatches
    mismatch_rows = df[df['Match'] == False]

    if len(mismatch_rows) > 0:
        mismatches.append({
            'cluster_id': cluster_id,
            'n_mismatches': len(mismatch_rows),
            'details': mismatch_rows.to_dict('records')
        })
    else:
        perfect_matches.append(cluster_id)

print(f"\nResults:")
print(f"  Perfect matches: {len(perfect_matches)} clusters")
print(f"  Mismatches found: {len(mismatches)} clusters")
print("="*80)

if mismatches:
    print("\nClusters with consensus mismatches:")
    print("="*80)

    for mismatch in mismatches:
        cluster_id = mismatch['cluster_id']
        n_mismatches = mismatch['n_mismatches']
        details = mismatch['details']

        print(f"\nCluster {cluster_id}: {n_mismatches} mismatch(es)")
        for detail in details:
            network = detail['Network']
            calc = detail['Calculated_Consensus']
            stored = detail['Stored_Consensus']
            freq = detail['Frequency_in_States']

            print(f"  - {network:8s}: Calculated={calc}, Stored={stored}, Frequency={freq:.1%}")
            if stored == 1 and calc == 0:
                print(f"             ⚠️  PROBLEM: Network in stored consensus but only in {freq:.1%} of states!")
            elif stored == 0 and calc == 1:
                print(f"             ⚠️  PROBLEM: Network NOT in stored consensus but in {freq:.1%} of states!")

    # Save summary
    summary_df = pd.DataFrame([
        {
            'Cluster_ID': m['cluster_id'],
            'N_Mismatches': m['n_mismatches'],
            'Networks': ', '.join([d['Network'] for d in m['details']])
        }
        for m in mismatches
    ])

    summary_path = input_dir / 'consensus_mismatch_summary.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"\n{'='*80}")
    print(f"Saved mismatch summary to: {summary_path}")
else:
    print("\n✓ All clusters have perfect consensus matches!")

print("="*80)
