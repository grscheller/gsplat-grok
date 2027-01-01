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

TODO: verify/decide on above loose ends

#### Decisions

- PyTorch CUDA variant pinned to cu130 via an explicit uv index
- Python 3.14 via uv; move to newer Python once torch + torchvision support it
- gsplat `main` cloned unmodified alongside this repo; record the commit built against
- Docker is the container target (work-group standard); base image parameterized
  via `ARG BASE_IMAGE` for a later move to an approved base
- INRIA reference implementation excluded (non-commercial license)

