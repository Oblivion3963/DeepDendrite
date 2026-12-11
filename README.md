# Source code of DeepDendrite (adapted for NEURON 9.0.2 GPU) and the demos in the paper.

- `src/DeepDendrite`: Source code of DeepDendrite (GPU/OpenACC solver with DHS scheduling and AI training extensions).
- `src/all_mechanisms`: Unified MOD files compatible with both NEURON 9.0.2 (C++ compilation) and DeepDendrite.
- `src/nrn_modify`: Legacy modified NEURON 7.6 source (no longer required when using NEURON 9.0.2).
- `Figure_3_4`: Standalone CUDA solver benchmarks.
- `Figure5`: Spine-level human pyramidal neuron models.
- `Figure6`: Image classification on MNIST dataset (HPC-Net).

## 1. Prerequisites (Linux + NVIDIA GPU)

- **NEURON 9.0.2** (with GPU/CoreNEURON support installed and `nrnivmodl` / `python3` with `neuron` available in `PATH`)
- **NVIDIA HPC SDK (NVHPC)** (providing `nvc`, `nvc++`, OpenACC, and MPI wrappers `mpicc` / `mpicxx`)
- **CUDA Toolkit >= 11.x**
- **CMake >= 3.15**
- **Python >= 3.8** (`numpy`, `matplotlib`)

> **Note**: Unlike the original NEURON 7.6 setup, you no longer need to compile `src/nrn_modify`. Section/node mappings (`secnamelist*.txt` and `map_node2sec*`) are now exported directly via NEURON 9.0.2's Python API (`export_sec_node_mapping` in `commonutils.py`), and DeepDendrite natively parses NEURON 9.0.2 `bbcore_write` datasets (`1.2`–`1.7`, including `1.6`).

## 2. Compile DeepDendrite (GPU / OpenACC):

```bash
cd src/DeepDendrite
# Set GPU_ARCH to your GPU compute capability:
#   70 = V100, 80 = A100, 86 = RTX 3090, 89 = RTX 4090/L40, 90 = H100
GPU_ARCH=80 bash install.sh
```

Optional environment variables for `install.sh`:
- `NVHPC_MODULE`: Environment module path/name for NVIDIA HPC SDK (if using `module load`)
- `GPU_ARCH`: Target NVIDIA compute capability (default: `80`)
- `INSTALL_PREFIX`: Install destination (default: `<repo>/install`)
- `ADDITIONAL_MECHPATH`: Path to MOD files (default: `<repo>/src/all_mechanisms`)
- `NJOBS`: Parallel build jobs (default: `nproc`)

## 3. Evaluate the run time of solving equations with various methods:

Follow the `README.md` in `Figure_3_4`.

## 4. Run the demo of spine-level model (Figure 5):

```bash
cd Figure5/run_samples
python3 run.py
```

For more details see `Figure5/run_samples/README.md`.

## 5. Run the demo of image classification task (Figure 6):

```bash
cd Figure6/run_samples
python3 run.py       # training and testing
python3 run_test.py  # testing only with pre-trained model weights
```

Optional environment variables for demo scripts:
- `NRNIVMODL`: Override `nrnivmodl` executable path (defaults to `nrnivmodl` in `PATH`)
- `DEEPDENDRITE_BIN`: Override `deepdendrite` executable path (defaults to `../../install/bin/deepdendrite`)

For more details see `Figure6/run_samples/README.md`.
