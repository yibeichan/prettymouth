# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, etc.) working in
this repository. For a human-facing description of the project, see
[README.md](README.md).

## Project status — FROZEN

This codebase backs:

> Yibei Chen, Zaid Zada, Samuel A. Nastase, F. Gregory Ashby, Satrajit S. Ghosh;
> Context modulates brain state dynamics and behavioral responses during
> narrative comprehension. *Imaging Neuroscience* 2026; 4 IMAG.a.1116.
> doi: [https://doi.org/10.1162/IMAG.a.1116](https://doi.org/10.1162/IMAG.a.1116)

The paper is accepted and published. The repo is tagged at `v1.0-published`.
**Do not refit HMMs, recluster, change the atlas, or rerun the GLMM pipeline
without explicit user instruction** — the published figures depend on the
exact pipeline frozen at that tag. Read/explain tasks are always fine;
"improvements" that touch the analysis chain need a user gate.

## Scientific framing

- **Paradigm.** Two listener groups heard the same narrative audio
  (*Pretty Mouth and Green My Eyes* by J.D. Salinger) but received
  different short framing paragraphs before listening: one priming an
  *affair* interpretation, one priming a *paranoia* interpretation.
  **`affair` and `paranoia` are story-context labels, not demographic
  or clinical groups.**
- **Source data.** Raw fMRI is from the Hasson-lab `narratives` dataset
  via DataLad: <https://datasets.datalad.org/?dir=/labs/hasson/narratives>.
  Not redistributed in this repo.
- **Sample.** **38 participants** (19 affair + 19 paranoia), dropped from
  40 after QC.
- **Atlas.** Kong 2022 17-network parcellation, 400 parcels.
- **Statistical framework.** Bayesian mixed-effects logistic regression
  (`statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM`), fit by
  MAP with VB fallback. See `script/utils/glmm.py`. Evidence reported
  as Bayes factors with categorical labels (Anecdotal / Moderate /
  Strong / Extreme); credibility at FDR < 0.05 over BF-derived posterior
  probabilities. No frequentist p-value cliffs.

## Naming conventions

- **`*_RR_*`** in script and notebook names = **Review & Revision** —
  added during the journal review cycle. Parallel analysis chains kept
  alongside the originals for provenance.
- **`th_080`** etc. = clustering similarity threshold (0.80).
- **`combined` / `affair` / `paranoia` / `balanced`** in output folder
  names = GLMM data scope (see below).

## Three-scope GLMM design

`09_brain_content_glmm.py` runs each cluster under three data scopes:

| Scope      | HMM source                          | Subjects                |
|------------|-------------------------------------|-------------------------|
| `combined` | One HMM fit on all 38 subjects      | 19 affair + 19 paranoia |
| `balanced` | HMM fit on a fixed-seed subset      | 9 affair + 10 paranoia  |
| `paired`   | Separate HMMs per group             | 19 + 19 from own models |

Full matrix in [`docs/glmm_three_scope_design.md`](docs/glmm_three_scope_design.md).

## ⚠️ Known gotchas (read before editing)

1. **HMM random-seed propagation.** Fixed in commit `c20c77e` (2025-09-18).
   The EM `random_state` was varied across parallel attempts, but **mean**
   initializations were silently identical because the seed wasn't
   propagated into the mean-init code. Symptom: multi-init runs appeared
   to explore parameter space but converged from the same starting means.
   If you touch HMM init in `04_single_group_hmm_ntw.py`, preserve
   per-attempt seeding of *both* EM and mean init.

2. **Consensus-pattern audit.** `script/utils/pattern_cluster.py:472`:
   ```python
   consensus = np.mean(patterns, axis=0) >= 0.5
   ```
   The `patterns` array does not reliably contain the binary significant
   features it should. `cluster_info.json` ends up storing consensus
   patterns that include networks present in **0 %** of cluster members.
   **44 of 270 clusters (16.3 %) are affected** at threshold 0.80.
   **Figure 3 (Cluster 2) is unaffected** — verified in
   [`docs/consensus_pattern_audit.md`](docs/consensus_pattern_audit.md).
   If you rely on `cluster_info.json` consensus patterns for any cluster
   other than the published ones, recompute from member states first.

3. **Long-running SLURM jobs.** HMM (`04_*.sh`) and GLMM (`09_*.sh`)
   array jobs consume hours of HPC time and 16 GB per cell.
   **Never `sbatch` automatically.** Surface the command; let the user
   submit.

## Data flow (load-bearing)

1. **Raw fMRI** (Hasson narratives) → postprocessing
   (`01_postproc.{py,sh}`): smoothing, detrending, z-scoring.
2. **Preprocessed data** → parcel extraction (`02_extract_parcels.py`)
   using Kong-2022 atlas.
3. **Network time series** → `03_get_networks.py`.
4. **HMM fitting** → `04_single_group_hmm_ntw.{py,sh}` (per group ×
   n_states; SLURM array). `HMMConfig` dataclass, `SingleGroupHMM` class.
5. **Model selection** → `05_model_comp.py` (AIC + BIC + LOOCV).
6. **Pattern clustering** → `06_state_pattern_cluster.py`
   (similarity-based clustering of state patterns across n_states models).
7. **Cluster → state-sequence mapping** → `07_extract_cluster_data.py`,
   `07_map_cluster2stateseq.py`. R&R additions: `07_RR_cluster_stability`,
   `07_RR_cluster_viz`, `07_RR_correlation`, `07_RR_individual_states`,
   `07_RR_summarize_consensus`, `07_RR_test_plot`.
8. **Behavioral / stimulus annotation** → `08_behav_proc*.py`,
   `08_stimuli_annot*.py`.
9. **GLMM coupling** → `09_brain_content_glmm.{py,sh}` (brain ↔ content),
   `09_behavior_content_glmm*.py` (behavior ↔ content).
10. **Result formatting** → `10_result2md.py` + `utils/result2md.py`.

## Data organization

- **Input data (raw BIDS fMRI)**: Hasson-lab `narratives` dataset on DataLad — <https://datasets.datalad.org/?dir=/labs/hasson/narratives>. Not redistributed in this repo. Subjects used = the 38 in `data/affair_ids.txt` + `data/paranoia_ids.txt`.
- **Parcellation atlases**: `data/` (in repo).
- **Subject lists**: `data/affair_ids.txt`, `data/paranoia_ids.txt` (in repo).
- **Outputs**: `output_RR/` (one subdir per step). The frozen version-of-record outputs are archived on OSF for citation and replication: [osf.io/7aqth](https://osf.io/7aqth/) — 5 tarballs + per-file sha256 manifest + directory-to-script provenance map. See [`OUTPUT_MAP.md`](https://osf.io/7aqth/) on the OSF project.

**Note on hard-coded paths in scripts.** The frozen `script/*.py` and `script/*.sh` files at tag `v1.0-published` contain absolute paths from the original HPC environment that this pipeline ran in. Anyone re-running the pipeline elsewhere should override input/output paths via the scripts' CLI arguments or environment variables — do not edit the frozen scripts in place. Paths in this AGENTS.md guide are deliberately repo-relative.

## Agent guardrails — quick reference

- ✅ Read code, explain methods, summarize results, draft new figures
  from existing outputs.
- ✅ Add new analyses in `script/` with new step numbers; do not edit
  numbered steps in place.
- ⚠️ Touching `04_*` (HMM), `05_*` (model comp), `06_*` (clustering),
  `07_*` (cluster mapping) requires explicit user instruction — these
  are paper-load-bearing.
- ⚠️ Any change to `script/utils/pattern_cluster.py` should be paired
  with a re-audit via `07_RR_summarize_consensus.py`.
- ❌ Do not `sbatch` without an explicit ask. Do not re-fit HMMs.
  Do not swap the atlas. Do not change the GLMM family.

## Development environment

- Create env: `conda env create -f environment.yml` (Python 3.10).
- Activate: `conda activate prettymouth` or `micromamba activate prettymouth`.
- Key deps: `hmmlearn`, `nilearn`, `scipy`, `scikit-learn`, `statsmodels`
  (GLMM), `matplotlib`, `seaborn`. SLURM for HPC submission.

## SLURM jobs

```bash
sbatch script/01_postproc.sh
sbatch script/04_single_group_hmm_ntw.sh   # array: groups × n_states
sbatch script/09_brain_content_glmm.sh     # array: thresholds × clusters × scopes

squeue -u $USER
tail -f logs/group_hmm_*.out
```
