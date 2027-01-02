# Grokking the nerfstudio-project/gsplat library

## Purpose

To document the process of learning the Nerfstudio gsplat library.

The gsplat library is an independent, Apache-2.0-licensed implementation
of the technique introduced in 3D Gaussian Splatting for Real-Time
Radiance Field Rendering (Kerbl et al., SIGGRAPH 2023). It does not
derive from INRIA's reference code, which is under a non-commercial
license and is deliberately not used here.

## GitHub repos

- [gsplat library](https://github.com/nerfstudio-project/gsplat) library
- [Original INRIA](https://github.com/graphdeco-inria/gaussian-splatting) reference implementation
- [gsplat-grok](https://github.com/grscheller/gsplat-grok) project (this effort)

## Papers

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://dl.acm.org/doi/10.1145/3592433).

## License inventory

- gsplat-grok: Apache-2.0
- gsplat: Apache-2.0
- glm (gsplat submodule, compiled in): MIT
- PyTorch: BSD-3-Clause
- NVIDIA/CUDA base images: NVIDIA Deep Learning Container License (not OSS)
  proprietary licenses, redistributable (not OSS)
- NVIDIA CUDA pip wheels (nvidia-*, cuda-toolkit, via torch cu130): NVIDIA
- CUDA toolkit on host (/usr/local/cuda-13.0): NVIDIA CUDA EULA
- INRIA reference implementation: excluded (non-commercial)

## Project Log

### 2027-01-01

#### Started this project Log

To track what was done in this project. Includes some initial reference
materials. 

#### Initial system specs [host:godel2]

- GPU: NVIDIA RTX 4080 SUPER 16 GB (Ada, sm_89); display driven by AMD iGPU,
  so the 4080 is dedicated to compute
- Driver: 620.85.02 (CUDA UMD 13.5)
- OS: Pop!_OS 24.04, kernel 7.3.9
- Docker: Ubuntu `docker.io` 29.1.3; default runtime `runc`
- NVIDIA Container Toolkit 1.20.3, from NVIDIA's libnvidia-container apt repo;
  `nvidia` runtime already registered with Docker (no host changes made)
- Found: the libnvidia-container repo's `experimental` channel is enabled
  (pending discussion with collaborators)
- No NVIDIA CUDA apt repo configured; nvcc presumed absent (to confirm)

#### Decisions

- PyTorch CUDA variant pinned to cu130 via an explicit uv index
- Python 3.14 via uv; move to newer Python once torch + torchvision support it
- gsplat `main` cloned unmodified alongside this repo; record the commit built against
- Docker is the container target (work-group standard); base image parameterized
  via `ARG BASE_IMAGE` for a later move to an approved base
- INRIA reference implementation excluded (non-commercial license)
- Leaning towards disabling the libnvidia-container repo's `experimental`
  channel. Not needed while working "tutorials." Should shorten
  compile times. (Need to consult other users of godel2).

#### Disabled libnvidia-container experimental channel [host:godel2]

- Commented out the `experimental` line in
  /etc/apt/sources.list.d/nvidia-container-toolkit.list; original saved to
  ~/nvidia-container-toolkit.list.orig
- Likely enabled earlier for DeepSeek experimentation (since removed); not needed
  for this work, and it risks apt pulling release candidates onto a shared machine
- Installed toolkit 1.20.3-1 came from stable; no downgrade needed
- Resolves the "experimental channel" loose end in Initial system specs

#### Smoke tests [host:godel2]

- nvcc: not installed on host
- User grs is in the docker group (no sudo needed)
- GPU passthrough: PASS. `docker run --rm --gpus all nvidia/cuda:13.0.3-base-ubuntu24.04 nvidia-smi`
  shows RTX 4080 SUPER, driver 620.85.02, CUDA UMD 13.5; GPU idle (2 MiB, P8)
- Image CUDA runtime: 13.0.3 (`printenv CUDA_VERSION`), i.e. driver ceiling 13.5 vs
  image runtime 13.0 are independent
- Devel image nvcc: release 13.0, V13.0.88. Matches the cu130 torch pin. Ran without
  `--gpus`, so "driver not detected" warning is expected; note `docker build` has no GPU,
  so TORCH_CUDA_ARCH_LIST must be set explicitly (8.9 for this GPU)
- Digests:
  - nvidia/cuda:13.0.3-base-ubuntu24.04
    sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
  - nvidia/cuda:13.0.3-devel-ubuntu24.04
    sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266

### 2027-01-02

#### CUDA 13.0 toolkit on host [host:godel2]

- Added NVIDIA CUDA apt repo (ubuntu2404) via `cuda-keyring` 1.1-1
- `cuda-keyring` installs /etc/apt/preferences.d/cuda-repository-pin-600, which
  raises ALL packages labeled "NVIDIA CUDA" (including driver packages) to 600.
  Moved to backup/; replaced with cuda-repo-low-priority (`l=NVIDIA CUDA`, 100),
  so NVIDIA-only packages install only when requested
- Pop's own pin (pop-default-settings: `o=pop-os-release` at 1001) already
  protects Pop-carried driver packages; the 100 pin covers the rest
- Simulated first: 64 new packages, no driver packages, nothing removed;
  nsight tools from NVIDIA as versioned packages
- Installed `cuda-toolkit-13-0` 13.0.3-1 (~6.5 GB) under /usr/local/cuda-13.0;
  matches the 13.0.3 container images
- update-alternatives: /usr/local/cuda, /usr/local/cuda-13 -> cuda-13.0;
  /usr/local/bin/nsys, nsys-ui (on every user's PATH); /etc/cufile.json
- Pulled in `default-jre` (dependency of the Nsight IDE)
- Shell config (grs, in config files): CUDA_HOME=/usr/local/cuda-13.0 and
  $CUDA_HOME/bin on PATH; LD_LIBRARY_PATH deliberately not set
- Verified: nvcc release 13.0, V13.0.88 (same as the devel image); driver packages
  unchanged vs. backup/nvidia-pkgs-before.txt; /usr/local/cuda and cuda-13 are
  update-alternatives links to cuda-13.0
- /etc/ld.so.conf.d cuda entries add /usr/local/cuda/targets/x86_64-linux/lib and
  /usr/local/cuda-13/targets/x86_64-linux/lib (follow alternatives, not the 13.0 pin)
- Backups: backup/cuda-repository-pin-600, backup/nvidia-pkgs-before.txt,
  backup/cuda-sim.txt

#### gsplat build [host:godel2]

- gsplat `main` at 399be6ee57e31cfe25320638e9830f4507b600da (2026-12-31),
  version 1.6.0, cloned unmodified with submodules (glm 2d4c4b4, googletest d72f9c8)
- First `uv sync`: ~20 min, nearly all of it compiling gsplat's CUDA extension
  (sm_89 only, BUILD_EXPERIMENTAL=0)
- ptxas processes each needing up to ~7 GB RSS (RasterizeToPixelsFromWorld3DGS kernels);
  MAX_JOBS lowered from 12 to 6 so parallel heavy kernels can't exhaust RAM
  (~59 GB available, shared with other services)
- Resolved: torch 2.14.1+cu130, torchvision 0.29.1+cu130, cuda-toolkit 13.0.3
  (pip), Python 3.14 (uv-managed)
- cu130 index tops out at torch 2.14.x; PyPI default is CUDA 13.2 as of torch 2.16.
  Moving past 2.14 means migrating index, host toolkit and image to 13.2 together
- Smoke test: PASS. torch 2.14.1+cu130, CUDA 13.0, RTX 4080 SUPER visible;
  gsplat 1.6.0 with prebuilt extension (gsplat.csrc imports, no JIT build)

#### gsplat build lessons learned [host:godel2]

- Changing any [tool.uv.extra-build-variables] value (e.g. MAX_JOBS 12 -> 6)
  invalidates uv's cached gsplat wheel: full rebuild (~30 min at MAX_JOBS=6),
  since each build runs in a fresh isolated env and ninja sees new compile
  commands. Peak: two cicc processes at 6.1 + 4.2 GB RSS

#### gsplat build maintenance issue 

- After pulling gsplat main: re-check `dependency-metadata` against setup.py's
  INSTALL_REQUIRES, then `uv sync --reinstall-package gsplat` (uv's cache keys
  on gsplat's pyproject.toml/setup.py only, so source-only changes are missed)

