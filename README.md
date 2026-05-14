# dehaze-gpu

Real-time image and video dehazing with CPU, CUDA, and OpenCL backends. Implements two algorithms:

- **DCP** — Dark Channel Prior (He et al. 2009) with guided-filter transmission refinement, CLAHE post-processing, and saturation boost
- **Fusion** — Multi-Scale Fusion (Ancuti et al. TIP 2013) via Laplacian pyramid

Backend is auto-detected at runtime — falls back gracefully if CUDA/OpenCL is unavailable.

---

## Requirements

| Dependency | Min version |
|---|---|
| CMake | 3.18 |
| OpenCV | 4.5 |
| CUDA Toolkit *(optional)* | 11.0 |
| OpenCL *(optional)* | built into macOS / most GPUs |

### Install OpenCV

**macOS**
```bash
brew install opencv
```

**Ubuntu/Debian**
```bash
sudo apt install libopencv-dev
```

**Windows** — see Windows section below.

---

## Windows

### Prerequisites

1. **MSYS2** (recommended) — provides GCC toolchain + pacman package manager.  
   Download and install from <https://www.msys2.org/>, then open **MSYS2 MinGW 64-bit** shell.

2. Install dependencies inside that shell:
   ```bash
   pacman -Syu
   pacman -S mingw-w64-x86_64-toolchain \
             mingw-w64-x86_64-cmake \
             mingw-w64-x86_64-opencv \
             mingw-w64-x86_64-ninja
   ```

3. *(Optional)* **CUDA** — install [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) for Windows. Requires an NVIDIA GPU.

4. *(Optional)* **OpenCL** — ships with GPU drivers (NVIDIA, AMD, Intel). No extra install needed.

### Build (MSYS2 MinGW 64-bit shell)

```bash
git clone https://github.com/AKHILESHKOTEGAR/dehaze-gpu.git
cd dehaze-gpu
mkdir build && cd build
cmake .. -G "Ninja" -DCMAKE_BUILD_TYPE=Release
ninja
```

Binary lands at `build/dehaze.exe`.

### Alternative — Visual Studio + vcpkg

> **Note:** `CMakeLists.txt` uses GCC-only flags (`-O3`, `-Wall`, `-Wextra`). Before building with MSVC, replace that block:
> ```cmake
> # replace the CXX flags block with:
> target_compile_options(dehaze PRIVATE
>     $<$<COMPILE_LANGUAGE:CXX>:/O2 /W3>
> )
> ```

1. Install [vcpkg](https://vcpkg.io/) and OpenCV:
   ```powershell
   vcpkg install opencv4:x64-windows
   ```
2. Open **Developer PowerShell for VS 2022**:
   ```powershell
   git clone https://github.com/AKHILESHKOTEGAR/dehaze-gpu.git
   cd dehaze-gpu
   mkdir build; cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release `
            -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
   cmake --build . --config Release
   ```
   Binary at `build\Release\dehaze.exe`.

### Usage (Windows)

Replace `./build/dehaze` with `.\build\dehaze.exe` (MSYS2) or `.\build\Release\dehaze.exe` (MSVC):

```powershell
# Single image
.\build\dehaze.exe -i hazy.jpg -o out.jpg --show -b auto

# Webcam real-time
.\build\dehaze.exe -i cam --show

# Batch process folder
.\build\dehaze.exe --batch .\hazy_images\ -b opencl
```

OpenCL works on Windows with any modern GPU. CUDA requires NVIDIA. CPU backend always available.

---

## Build (macOS / Linux)

```bash
git clone https://github.com/AKHILESHKOTEGAR/dehaze-gpu.git
cd dehaze-gpu
./scripts/build.sh
```

Binary lands at `./build/dehaze`. The script auto-detects CUDA and OpenCL — no flags needed.

Manual build:
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

---

## Usage

```
./build/dehaze [options]

  -i <path>        Input image, video, or 'cam' for webcam
  -o <path>        Output path
  -g <path>        Ground truth image (enables PSNR/SSIM metrics)
  -b <backend>     cpu | cuda | opencl | auto  (default: auto)
  -m <method>      dcp | fusion | both         (default: dcp)

  --omega <f>      Haze removal strength [0,1]  (default: 0.95)
  --patch <n>      Dark channel patch size       (default: 15)
  --t-min <f>      Transmission floor            (default: 0.1)
  --gf-r <n>       Guided filter radius          (default: 40)
  --no-clahe       Disable CLAHE post-processing
  --show           Display side-by-side comparison window
  --save-trans     Save transmission map alongside result
  --batch <dir>    Dehaze all images in a directory
  --benchmark <n>  Run n times and report average timing
```

### Examples

```bash
# Single image, auto-pick best backend, show result
./build/dehaze -i hazy.jpg -o out.jpg --show -b auto

# Compare both algorithms
./build/dehaze -i hazy.jpg -o out.jpg -m both --show

# Batch process a folder (outputs saved to <dir>/dehazed/)
./build/dehaze --batch ./hazy_images/ -b opencl

# Webcam real-time
./build/dehaze -i cam --show

# Benchmark all backends
./scripts/benchmark.sh hazy.jpg 30
```

---

## Project Structure

```
dehaze-gpu/
├── src/
│   ├── main.cpp          # CLI entry point
│   ├── dehazer.cpp/hpp   # DCP pipeline, backend dispatch
│   ├── fusion.cpp/hpp    # Laplacian pyramid fusion
│   └── metrics.cpp/hpp   # PSNR, SSIM, fog density, contrast
├── cuda/
│   ├── cuda_dehazer.cu   # CUDA kernels
│   └── cuda_dehazer.hpp
├── opencl/
│   ├── ocl_dehazer.cpp   # OpenCL host code
│   ├── ocl_dehazer.hpp
│   └── kernels/
│       ├── dark_channel.cl
│       ├── guided_filter.cl
│       └── radiance.cl
├── scripts/
│   ├── build.sh          # Configure + build
│   └── benchmark.sh      # Benchmark all backends
└── CMakeLists.txt
```

---

## Metrics

Without ground truth, the tool reports:
- **Fog density** — lower is better
- **Contrast** — higher is better

With `-g <ground_truth>`:
- **PSNR** (dB)
- **SSIM**

---

## macOS Note

CUDA requires an NVIDIA GPU — not available on Apple Silicon or Intel Macs. OpenCL works natively on all Macs. Use `-b opencl` or `-b auto`.
