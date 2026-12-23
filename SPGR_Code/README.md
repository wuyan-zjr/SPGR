# SPGR

Short-Path Gradient Regularization: A Scale-Adaptive Deployment Framework for Free Energy Estimation

## 1. Environment setup

For Linux with an NVIDIA GPU and a driver compatible with CUDA 12.8, use the following commands.

```bash
conda create -n spgr -c conda-forge python=3.11 pip git openmm openmmtools mdtraj numpy scipy matplotlib tqdm pyyaml
conda activate spgr
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchcfm git+https://github.com/noegroup/bgflow.git
```

## 2. Data preparation

We reuse the [FEAT](https://github.com/jiajunhe98/FEAT) benchmarks. Download the aligned samples and matching scores for your system from [Hugging Face](https://huggingface.co/datasets/JJHE/FEAT) and place them directly in `data/` with their original filenames.

## 3. Run SPGR

From the repository root, pass the filename in `config/` without `.yaml`. For example, `lj128_si_repap` loads [config/lj128_si_repap.yaml](config/lj128_si_repap.yaml).

Choose one command for the SI baseline, velocity head, force head or both heads, respectively.

```bash
python main_train.py --config lj128_si
python main_train.py --config lj128_si_repap_speed
python main_train.py --config lj128_si_repap_force
python main_train.py --config lj128_si_repap
```

Replace `lj128` with `lj79` or `aldp` to run LJ79 or ALDP-S.
