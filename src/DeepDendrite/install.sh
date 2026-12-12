#!/usr/bin/env bash
set -euo pipefail

# Build and install DeepDendrite (GPU/OpenACC version) for use with NEURON 9.0.2
# Usage:
#   GPU_ARCH=80 bash install.sh
# Optional environment variables:
#   NVHPC_MODULE        - module name/path for NVIDIA HPC SDK (if using environment modules)
#   GPU_ARCH            - NVIDIA GPU compute capability (default: 80; e.g., 70=V100, 80=A100, 86=RTX3090, 89=RTX4090/L40, 90=H100)
#   INSTALL_PREFIX      - installation directory (default: ../../../install)
#   ADDITIONAL_MECHPATH - MOD files directory (default: ../../all_mechanisms)
#   NJOBS               - parallel make jobs (default: nproc or 16)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ARCH="${GPU_ARCH:-80}"
INSTALL_PREFIX="${INSTALL_PREFIX:-${SCRIPT_DIR}/../../install}"
ADDITIONAL_MECHPATH="${ADDITIONAL_MECHPATH:-${SCRIPT_DIR}/../all_mechanisms}"
NJOBS="${NJOBS:-$(nproc 2>/dev/null || echo 16)}"

if [[ -n "${NVHPC_MODULE:-}" ]]; then
    module load "${NVHPC_MODULE}"
fi

# Prefer NVHPC-wrapped MPI compilers (mpicc/mpicxx backed by nvc/nvc++)
export CC="${CC:-mpicc}"
export CXX="${CXX:-mpicxx}"
CUDA_HOST_CC="${CUDA_HOST_COMPILER:-$(which gcc)}"

rm -rf "${SCRIPT_DIR}/build"
mkdir -p "${SCRIPT_DIR}/build"
cd "${SCRIPT_DIR}/build"

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS:STRING="-O2 -mp -DR123_USE_SSE=0" \
    -DCMAKE_CXX_FLAGS:STRING="-O2 -mp -DR123_USE_SSE=0" \
    -DGPU_ARCH="${GPU_ARCH}" \
    -DCOMPILE_LIBRARY_TYPE=STATIC \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DADDITIONAL_MECHPATH="${ADDITIONAL_MECHPATH}" \
    -DCUDA_HOST_COMPILER="${CUDA_HOST_CC}" \
    -DCUDA_PROPAGATE_HOST_FLAGS=OFF \
    -DENABLE_SELECTIVE_GPU_PROFILING=ON \
    -DENABLE_OPENACC=ON \
    -DAUTO_TEST_WITH_SLURM=OFF \
    -DAUTO_TEST_WITH_MPIEXEC=OFF \
    -DFUNCTIONAL_TESTS=OFF \
    -DUNIT_TESTS=OFF

make -j"${NJOBS}"
make install

echo "DeepDendrite installed to ${INSTALL_PREFIX} (GPU_ARCH=sm_${GPU_ARCH})"
