# Interfacial Zn Enrichment and High Resistance Ratio in Multication Spinel Oxide Memristors

Source code, trained seed-11 checkpoints, Quantum ESPRESSO inputs, and underlying experimental/numerical data for:

> **Interfacial Zn Enrichment and High Resistance Ratio in Multication Spinel Oxide Memristors** (*ACS Nano*)

## Repository Layout

- `fall_detector.py`: Hybrid CNN-GRU and pose-event SNN fall-detection model with empirical 0.1 V HRS/LRS readout sampling and binary weight mapping.
- `scripts/`
  - `eval_loso.py`: Four-fold leave-one-subject-out (LOSO) threshold calibration and held-out evaluation.
  - `eval_noise_robustness.py`: 11-level Gaussian, salt-and-pepper, and Poisson input-noise sweep with PSNR-driven pose degradation below 30 dB on frozen thresholds.
  - `build_video_labels.py`: Generates GMDCSA-24 video and frame label CSVs from a local dataset download.
  - `compute_gpa_strain.py`: Reproduces the numerical GPA strain arrays (`gpa_strain_fields.npz`) from `data/structure/tem_eds_gpa/hrtem_lattice.tif`.
- `models/`: Seed-11 four-fold LOSO checkpoints for both full-precision (`loso_fold1_seed11.pth` to `loso_fold4_seed11.pth`) and binary HRS/LRS (`loso_fold1_binary_seed11.pth` to `loso_fold4_binary_seed11.pth`) models. Additional seeds can be trained with `fall_detector.py --snn-binary-weights`.
- `pose_cache/`: Precomputed MediaPipe pose keypoint arrays (232 `.npz` and 160 `.npy` files covering TU Wien and GMDCSA-24 `Subject 1` to `Subject 4`).
- `dft/`: Quantum ESPRESSO 7.3 standalone inputs (`80/640 Ry`, `2 x 2 x 2` k-mesh), relaxed `.cif` supercells, five `8.400 A` CI-NEB `.xsf` images, and Figure 4 CSV tables (place PSLibrary 1.0.0 UPF pseudopotentials in `dft/qe_inputs/pseudo`).
- `data/`
  - `HRS.csv`, `LRS.csv`, `video_labels.csv`, `fall_video_frame_labels.csv`: Direct inputs used by `fall_detector.py --data-dir data` (`8,362` positive 0.1 V HRS readings and `2,223` positive 0.1 V LRS readings).
  - `structure/`: SEM, AFM (`Sa = 3.48 nm`), cross-sectional TEM/HRTEM, grain-boundary HAADF-STEM, indexed polycrystalline FFT, GPA strain maps and numerical fields (`1.27% / 1.44% / 1.34%` RMS for `eyy / exx / exy`), STEM-EDS maps and line scans, atomic-column coordinates/spacings, and depth-resolved XPS (`Figures 1-2`, `Figures S1-S4`).
  - `electrical/`: DC `I-V` sweeps, 0.01 V retention (`16,179 s` matched window, median paired ratio `4.42 x 10^4`, `n = 15,289` pairs; extended HRS to `50,029 s`), complete 10,047-cycle endurance and 9,971 valid switching pairs, pulse response, compliance-dependent sweeps, cycle 8,277 conduction fits, and 0.1 V SNN readout pools (`Figure 3`, `Figure S5`, `Notes S3, S7`).
  - `neural_network/`: Fall-15 keyframes, 15-D descriptor, centroid trajectories, LOSO integer confusion counts and three-seed metrics (`83.89 +/- 2.02%` full precision; `78.22 +/- 2.21%` binary HRS/LRS), SNN ablation, and full-precision plus binary (HRS/LRS) noise-robustness tables (`Figure 5`, `Figures S7-S8`, `Table S2`).

## External Video Datasets

Raw benchmark videos are not redistributed here. Download them from their original Zenodo releases (CC BY 4.0):

- **GMDCSA-24** (four-fold LOSO test set, 160 clips): <https://zenodo.org/records/13354453> (DOI: `10.5281/zenodo.13354453`; project repository: <https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos>)
- **Fall Database of TU Wien** (auxiliary training/validation split, 72 depth sequences): <https://zenodo.org/records/3886586> (DOI: `10.5281/zenodo.3886586`)

## Quick Start

```bash
pip install -r requirements.txt

# Evaluate the seed-11 full-precision LOSO checkpoints
python scripts/eval_loso.py --gmdcsa-dir /path/to/GMDCSA24 --zenodo-val-dir /path/to/tuwien_val

# Evaluate the seed-11 binary (HRS/LRS) LOSO checkpoints
python scripts/eval_loso.py --gmdcsa-dir /path/to/GMDCSA24 --zenodo-val-dir /path/to/tuwien_val --model-pattern "loso_fold{fold}_binary_seed11.pth"

# Reproduce GPA strain arrays from the raw HRTEM micrograph
python scripts/compute_gpa_strain.py
```

## Checksums

SHA-256 checksums for all 536 repository files (132.4 MB total, excluding `SHA256SUMS.txt`) are recorded in `SHA256SUMS.txt`.
