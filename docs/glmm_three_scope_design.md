# Three-Scope GLMM Design

Methodological notes for `script/09_brain_content_glmm.py` — the
Bayesian GLMM coupling brain-state occupancy to time-locked stimulus
content features. Each cluster is analysed under three parallel data
scopes (`combined`, `balanced`, `paired`) so reviewers can compare
effects under different definitions of "group" given the 19-vs-19 design.

## Data scopes

1. **Combined Analysis** (`--data_type combined --combined_group combined`)
   - Uses HMM models trained on all 38 subjects together
   - Data from: `/07_map_cluster2stateseq/th_XXX_combined_Xstates_clusterX/`
   - Subjects: 19 affair + 19 paranoia

2. **Balanced Analysis** (`--data_type combined --combined_group balanced`)
   - Uses HMM models trained on balanced subset
   - Data from: `/07_map_cluster2stateseq/th_XXX_balanced_Xstates_clusterX/`
   - Subjects: 9 affair + 10 paranoia (randomly selected, consistent across models)

3. **Paired Analysis** (`--data_type paired`)
   - Uses separate HMM models for each group
   - Data from:
     - `/07_map_cluster2stateseq/th_XXX_affair_Xstates_clusterX/`
     - `/07_map_cluster2stateseq/th_XXX_paranoia_Xstates_clusterX/`
   - Subjects: 19 affair (from affair model) + 19 paranoia (from paranoia model)

### Cluster to Model Pattern Mapping

Based on script 07 output (threshold 0.60):
- Cluster 1: 2states
- Cluster 2: 2states
- Cluster 3: 3states
- Cluster 4: 10states
- Cluster 5: 12states

### SLURM Script Configuration

- **Total jobs**: 75 (5 thresholds × 5 clusters × 3 data types)
- **Array range**: 0-74
- **Resources**: 12GB RAM, 30 min time limit per job

### Example Commands

```bash
# Combined analysis
python 09_brain_content_glmm.py \
    --threshold 0.60 \
    --data_type combined \
    --cluster_id 1 \
    --model_pattern 2states \
    --combined_group combined

# Balanced analysis
python 09_brain_content_glmm.py \
    --threshold 0.60 \
    --data_type combined \
    --cluster_id 1 \
    --model_pattern 2states \
    --combined_group balanced

# Paired analysis
python 09_brain_content_glmm.py \
    --threshold 0.60 \
    --data_type paired \
    --cluster_id 1 \
    --affair_model_pattern 2states \
    --paranoia_model_pattern 2states
```

### Submit SLURM Job

```bash
sbatch script/09_brain_content_glmm.sh
```

### Output Structure

Results saved to: `/output_RR/09_brain_content_glmm/`
- Combined: `cluster1_combined_2states_deviation_th060/`
- Balanced: `cluster1_combined_2states_deviation_th060/` (with balanced data)
- Paired: `cluster1_paired_a2states_p2states_deviation_th060/`

Each directory contains:
- `feature_summary.csv` - Main results for each content feature
- `cv_summary.csv` - Cross-validation results
- `metadata.json` - Analysis parameters
- `complete_results.npz` - Full results archive
- `analysis_*.log` - Detailed log file