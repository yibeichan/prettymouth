# Consensus Pattern Audit

Post-hoc verification of stored consensus patterns in `cluster_info.json`,
produced by `script/utils/pattern_cluster.py`. Reproduce with
`script/07_RR_summarize_consensus.py`.

**Bottom line.** The audit revealed a stale-pattern bug at
`pattern_cluster.py:472` affecting 44 of 270 clusters (16.3 %) at
threshold 0.80. **Figure 3 (Cluster 2, used in the published paper) is
unaffected** — its consensus pattern is correct. Other clusters relying
on `cluster_info.json` consensus patterns should recompute from member
states before reuse.

## Overview
Analyzed all 270 clusters from threshold 0.80 clustering to verify consensus pattern calculation.

## Key Findings

### Statistics
- **Total clusters analyzed**: 270
- **Perfect matches**: 226 (83.7%)
- **Clusters with mismatches**: 44 (16.3%)
- **Total mismatched networks**: 49

### Problem Description
The stored consensus pattern in `cluster_info.json` **incorrectly includes networks** that appear in fewer than 50% of the cluster member states.

### Severity of Mismatches

**Critical Issue**: Most mismatches (41 out of 44 clusters) show networks with **0% frequency** in the stored consensus!

This means the consensus pattern includes networks that are not present in ANY of the individual states in the cluster.

#### Breakdown:
- **41 clusters**: Networks with 0% frequency incorrectly in consensus
- **3 clusters**: Networks with <50% frequency incorrectly in consensus
  - Cluster 6: Lang at 37.5%
  - Cluster 31: Vis-C at 33.3%
  - Cluster 66: Lang at 33.3%

### Most Affected Networks
Networks most frequently appearing incorrectly in consensus (0% frequency):
- SVA-A: 6 occurrences
- DA-B: 6 occurrences
- Vis-C: 5 occurrences
- DMN-A: 4 occurrences
- DMN-C: 3 occurrences
- Lang: 3 occurrences
- Ctr-B: 3 occurrences
- SM-A: 3 occurrences

## Root Cause

The bug is in `script/utils/pattern_cluster.py` line 472:

```python
consensus = np.mean(patterns, axis=0) >= 0.5
```

This calculation is done on the `patterns` array which comes from:
```python
patterns = np.array([m['pattern'] for m in members])
```

The issue is that `m['pattern']` refers to the **binary significant features** stored during clustering, but there appears to be a mismatch between:
1. What patterns are stored when clustering is performed
2. What patterns are retrieved when consensus is calculated

## Impact on Published Results

### For Your Figure 3 (Cluster 2)
✅ **Good news**: Cluster 2 showed NO mismatches - the consensus is correct!

The Ctr-A discrepancy you noticed was legitimate:
- Ctr-A appears in only 11% of Cluster 2 states (2 out of 18)
- Correctly excluded from consensus
- Your figure3 plot happened to show one of the two states with Ctr-A

### For Other Analyses
⚠️ **Caution needed**: 16.3% of clusters have incorrect consensus patterns

The most concerning issue is clusters with 0% frequency networks in consensus - these are completely spurious features that don't exist in any member state.

## Recommendations

1. **Debug the pattern storage/retrieval** in `pattern_cluster.py` to identify why patterns don't match
2. **Re-run clustering** with fixed code to generate correct consensus patterns
3. **Re-examine any analyses** that depend on consensus patterns for clusters beyond the top few
4. **Verify threshold 0.70** results as well (used in your initial analysis)

## Files Generated

All analysis outputs are under `output_RR/07_RR_individual_states/th_080/` (relative to the pipeline's output root; archived on OSF at [osf.io/7aqth](https://osf.io/7aqth/)).

- Individual cluster visualizations: `cluster{N}_individual_states_analysis.png`
- Detailed comparisons: `cluster{N}_consensus_comparison.csv`
- Summary: `consensus_mismatch_summary.csv`

## Next Steps

1. Investigate why 0% frequency networks appear in consensus (likely a bug in how patterns are stored/retrieved)
2. Check if this affects threshold 0.70 clustering used in your main analysis
3. Determine if top clusters (1-10) are affected, as these are most likely to be used in downstream analyses
