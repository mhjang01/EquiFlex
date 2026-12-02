# EquiFlex

Flexible protein–ligand docking and virtual screening with an SE(3)-equivariant
flow-matching model (**EquiFlex**) paired with a built-in Reference-Calibrated
Mixture Density Network scorer (**PMF-Hybrid** / `PMF-MDN`).

Given a receptor structure, a set of pocket residues, and a ligand SMILES,
EquiFlex jointly samples ligand poses and flexible pocket side-chain
conformations, then scores each generated pose directly against its own
predicted receptor while reusing the frozen chemistry trunk representations
(`q_chem`) computed once during Flow Matching sampling.

## Installation

Requires Python 3.12, a CUDA 12.8 GPU, and [`uv`](https://docs.astral.sh/uv/).

```bash
git lfs install                 # model weights are stored via Git LFS
git clone https://github.com/mhjang01/EquiFlex.git
cd EquiFlex
uv sync                         # resolves the locked environment + installs equiflex
bash scripts/patch_unimol.sh    # applies the Uni-Mol v2 padding-invariance patch
```

`uv sync` installs the `equiflex` package (`src/` layout) in editable mode.
Prefix commands with `uv run`, or activate the environment with
`source .venv/bin/activate`.

Both released checkpoints are tracked via Git LFS:
- `weights/weights.ckpt` (~306 MB) — EquiFlex flow-matching model
- `weights/pmf_mdn.pt` (~2.5 MB) — Reference-Calibrated MDN scorer (`PMF-Hybrid`)

Ensure `git lfs install` ran before cloning (or run `git lfs pull` inside the
repository) so weight files are materialized rather than LFS pointer stubs.

> **Optional external scorer:** If you also wish to evaluate upstream
> [GenScore](https://github.com/sc8668/RTMScore) (`--genscore` or
> `scoring.genscore.enabled: true`), point `$GENSCORE_ROOT` at a checkout
> containing `GenScore/` and `trained_models/<model>.pth`. No external
> installation is required for the default `pmf_hybrid` scorer.

## Layout

```
src/equiflex/
  model/        SE(3)-equivariant flow-matching model, Lightning trainer, physics losses
  prep/         structure parsing (mmCIF/PDB), pocket selection, ESM3 & Uni-Mol featurization
  inference/    flow-matching sampler, cov-A physics guidance, pose writers, unified prep
  scoring/      Reference-Calibrated MDN (PMF-MDN / pmf_hybrid) pose & screening scorer
  dataprep/     dataset parse + featurize entrypoints
scripts/
  run_inference.py           single-system CLI or batch YAML inference + PMF-Hybrid scoring
  run_crossdock.py           CrossDock inference, PMF-Hybrid selection, and PoseBusters evaluation
  run_hts.py                 high-throughput screening of a SMILES library against one pocket
  select_pocket.py           pocket residues & catalytic metal ions at the 5.0 Å training cutoff
  train.py                   EquiFlex flow-matching training entrypoint
  build_scorer_cache.py      compact holo complex cache builder for PMF-MDN training
  cache_equiflex_single.py   frozen EquiFlex q_chem extractor for PMF-MDN training
  train_single_mdn.py        single-checkpoint PMF-MDN training entrypoint
  patch_unimol.sh            Uni-Mol v2 padding-invariance patch
configs/equiflex_config.yaml      training config of the released EquiFlex checkpoint
weights/weights.ckpt              released EquiFlex checkpoint (Git LFS)
weights/pmf_mdn.pt                released PMF-MDN scorer checkpoint (Git LFS)
data/5SAK_ZRY/                    bundled example system (inputs + precomputed features)
data/posebusters/benchmark.yaml   308-system PoseBusters manifest (pockets, SMILES, ions)
data_v2_plinder/splits.csv        PLINDER train/val/test split of the released model
```

## Pocket definition

EquiFlex was trained on pockets built by `equiflex.prep.parse.get_pocket_residues`:
every standard/modified amino-acid residue with a heavy atom within **5.0 Å** of
any reference ligand heavy atom, minus residues colliding with the ligand
(< 0.1 Å). Split crystallographic conformations (`altloc`) resolve to the
highest-occupancy conformer per residue and zero-occupancy dummy atoms are
masked cleanly.

Given a reference ligand pose:

```bash
uv run python scripts/select_pocket.py \
    --receptor data/5SAK_ZRY/inputs/5SAK_ZRY_protein.pdb \
    --ligand   data/5SAK_ZRY/inputs/5SAK_ZRY_ligand.sdf
```

prints a ready-to-paste `residues:` YAML block (and `ions:` for standalone metal
ions within 5.0 Å). Pass `--residues-cli` for the `--residues A:35 A:37 …` CLI
format.

Residue numbers match `parse_structure` indexing (`label_seq_id` for mmCIF, or
1-based chain residue index in file order for PDB); always take them from
`select_pocket.py` rather than counting author residue numbers by hand.

## Inference

A ready-to-run example (`5SAK_ZRY`) ships with precomputed features, so no
ESM3/Uni-Mol download is needed:

```bash
uv run python scripts/run_inference.py --config data/5SAK_ZRY/inference.yaml
```

Per system, the output directory receives:

| File | Content |
|---|---|
| `system_data/` | Featurized inputs (reused unless inputs change or `force_prepare: true`) |
| `sample_<i>/complex.cif` | Sampled pocket side chains merged into the full receptor |
| `sample_<i>/ligand.sdf` | Sampled ligand pose (with bond orders & stereochemistry) |
| `sample_<i>/trajectory_complex.cif` | Integration trajectory (`return_trajectory: true`) |
| `results.pt` | Coordinate tensors, `pmf_hybrid` scores, `best_sample`, physics loss, optional RMSD |
| `summary.md` | Ranked pose table (`pmf_hybrid`, physics loss, and optional RMSD / GenScore) |

`<output_root>/stats.jsonl` appends one JSON record per system with atom counts,
runtime, `best_sample`, `best_pmf_hybrid`, and per-sample metrics.

### Sampling & scoring recipe

The default v10 configuration runs 10 samples × 20 uniform Euler steps with
cov-A Tweedie physics guidance and `pmf_hybrid` pose selection:

```yaml
checkpoint: weights/weights.ckpt
output_root: ./inference_output
num_samples: 10
num_steps: 20
schedule: uniform
device: cuda
scoring:
  enabled: true
  checkpoint: weights/pmf_mdn.pt
  variant: pmf_hybrid
guidance:
  enabled: true
  t_start: 0.0
  scale: 100.0
  schedule: linear_decay
  bond_coef: 10.0
  angle_coef: 10.0
  vdw_coef: 1.0
  vdw_rec_rec_ratio: 0.15
  torsion_coef: 0.5
  chiral_coef: 1.0
  chiral_buffer: 0.5236
  vdw_buffer: 0.20
  grad_clip: 10.0
systems:
  my_system:
    protein:
      path: /path/to/receptor.pdb
      residues:
        A: [42, 43, 44, 80]
    ligand:
      smiles: "CC(=O)Nc1ccc(O)cc1"
      reference_sdf: /path/to/ref_ligand.sdf   # optional, enables RMSD
      ions: ["[Zn+2]"]                         # optional free metal ions
```

Single-system CLI mode is also supported:

```bash
uv run python scripts/run_inference.py \
    --receptor protein.pdb \
    --residues A:42 A:43 A:44 \
    --smiles "CC(=O)Nc1ccc(O)cc1" \
    --guidance \
    --output-dir ./output
```

## Pose & virtual-screening scoring (`PMF-Hybrid`)

Every pose is scored against its **own sampled flexible receptor** directly from
in-memory tensors (no PDB/CIF disk round-trip). During Flow Matching sampling,
the chemistry trunk already computes the frozen 512-dim atom single
representations (`q_chem`) once per complex; `run_inference.py` and `run_hts.py`
snatch `(rec_q_chem, lig_q_chem)` directly from that forward pass so
`PMF-MDN` adds negligible overhead (~1–2 ms per ligand batch).

`pmf_hybrid` (`hybrid_pmf_gated`) combines:
1. **Reference-Calibrated PMF attraction**: distance-shell spline baseline
   subtraction $\log(p_{\text{MDN}}(d) / p_{\text{ref}}(d))_+$ over $d \le 6\,\text{Å}$
   plus a learned steric clash penalty over $r_{\text{coord}}(i)+r_{\text{coord}}(j)-d$.
2. **Smooth pose-validity gate**: exponential gate combining pair clash severity
   and internal/intermolecular v10 physics energy.

## High-throughput screening

`run_hts.py` screens a SMILES/CSV/SDF library against a single receptor pocket.
The receptor is featurized once, library ligands are conformer-generated in a
process pool and Uni-Mol-embedded in GPU shards, and each ligand is sampled and
scored with `pmf_hybrid` reusing the sampler's `q_chem`:

```bash
uv run python scripts/run_hts.py --config hts.yaml [--limit N] [--force-prepare]
```

Minimal `hts.yaml`:

```yaml
checkpoint: weights/weights.ckpt
output_root: ./hts_output
device: cuda
num_samples: 8
num_steps: 20
keep_samples: best              # best | all | coords
guidance:
  enabled: true
  scale: 100.0
  schedule: linear_decay
receptor:
  path: data/5SAK_ZRY/inputs/5SAK_ZRY_protein.pdb
  reference:
    sdf: data/5SAK_ZRY/inputs/5SAK_ZRY_ligand.sdf   # or ccd: ZRY on a holo template
  pocket_cutoff: 5.0
  ions: auto
ligands:
  path: library.smi
scoring:
  select_by: mdn
  mdn:
    enabled: true
    checkpoint: weights/pmf_mdn.pt
    variant: pmf_hybrid
```

Outputs in `output_root`:
- `scores.csv` — per-pose `mdn` (`pmf_hybrid`), `physics_loss`, and optional `genscore`
- `pmf_variants.csv` — all PMF-MDN readout variants and raw physical components per pose
- `ranking.csv` — ligands ranked descending by best `select_by` pose score
- `poses/` — kept complex structures (`best`, `all`, or compact `coords` packs)

Re-running with the same `output_root` automatically resumes from prepared
shards and already-scored ligands.

## Cross-docking inference & PoseBusters evaluation

`scripts/run_crossdock.py` provides an end-to-end pipeline for the **CrossDock**
benchmark (covering apo/ensemble/AF2 cross-docking subsets such as `ApoRef`,
`CASF2016`, `DUDE27_HoloEns`, `Ensemble/CDK2`, `Ensemble/EGFR`, `Ensemble/FXA`,
and `GPCR_AF2`), combining:

1. **Pocket preparation** (5.0 Å training cutoff + automatic pocket metal ion
   detection + ESM-3 / Uni-Mol featurization; skipped automatically when
   `system_data/` is already present or reused via `--system-data-root`).
2. **Unbranched CrossDock sampling + in-pass `pmf_hybrid` scoring** (default:
   `--num-samples 40`, `--num-steps 20`, `--guidance-scale 300.0`, snatching
   `q_chem` directly from the Flow Matching chemistry trunk and recording
   symmetry-corrected ligand RMSD for every generated pose).
3. **PoseBusters evaluation (`PB-valid` & `ligand RMSD < 2.0 Å`)**: runs
   `PoseBusters('redock')` on each system's top-1 `pmf_hybrid` pose against its
   own jointly sampled receptor (`complex.cif`), excluding `rmsd_*` from the
   `pb_valid` conjunction and reporting both overall and per-subset success
   rates.

### Usage

Single GPU (prepare, sample, score, and evaluate in one command):

```bash
uv run python scripts/run_crossdock.py \
    --crossdock-root /path/to/CrossDock \
    --output-dir ./crossdock_output \
    --pb-workers 8
```

The script discovers `<subset>/<case>/{protein.pdb,ligand.sdf}` (and nested
`Ensemble/<target>/<case>/`) automatically. You can also pass a batch YAML
manifest via `--config`, filter subsets (`--subset ApoRef --subset GPCR_AF2`),
or cap the run (`--limit 10`) for a quick smoke test.

Multi-GPU sharded inference followed by merged PoseBusters evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_crossdock.py \
    --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \
    --num-shards 2 --shard-idx 0 --skip-eval &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/run_crossdock.py \
    --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \
    --num-shards 2 --shard-idx 1 --skip-eval &
wait

uv run python scripts/run_crossdock.py \
    --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \
    --eval-only --pb-workers 10
```

### Outputs

| File | Content |
|---|---|
| `predictions/<system_id>/results.pt` | All sampled coordinates, `pmf_hybrid`, `physics_loss`, `ligand_rmsd`, and `best_sample` |
| `predictions/<system_id>/sample_<best>/{complex.cif,ligand.sdf}` | Top-1 selected pose (or all poses with `--save-all-poses`) |
| `pmf_scores.csv` | Per-pose `pmf_hybrid` and auxiliary PMF-MDN scores |
| `rmsd_all.csv` | Per-pose symmetry-corrected ligand RMSD across all samples |
| `selected_poses.csv` | Full PoseBusters check table, `rmsd`, `pb_valid`, `lig_success`, and `lig_success_pb` for every top-1 pose |
| `summary.csv` | Overall median RMSD, `RMSD < 2 Å (%)`, `PB-valid (%)`, `PB-valid & RMSD < 2 Å (%)`, and best-of-N oracle |
| `by_subset.csv` | Same metrics broken down by CrossDock subset and `All` |
| `eval_metadata.json` | PoseBusters version, check list, selector, and evaluation protocol metadata |

## Training

### Flow-matching model (`EquiFlex`)

Prepare parsed and featurized systems (`equiflex.dataprep.metadata_extraction`
followed by `equiflex.dataprep.featurize_data`), then train:

```bash
uv run python scripts/train.py --config configs/equiflex_config.yaml --data-dir /path/to/data
```

### Scorer (`PMF-MDN`)

Build the holo scorer cache, extract frozen `q_chem` single representations from
`weights/weights.ckpt`, and train the single-checkpoint `PMF-MDN` head:

```bash
uv run python scripts/build_scorer_cache.py --data-root data_v2_plinder
uv run python scripts/cache_equiflex_single.py --checkpoint weights/weights.ckpt
uv run python scripts/train_single_mdn.py --out-dir checkpoints/pmf_mdn
```
