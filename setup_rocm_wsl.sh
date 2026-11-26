#!/usr/bin/env bash
#
# Set up ROCm 7.2 and a PyTorch 2.9.1 environment for this project in
# Ubuntu 24.04 under WSL2.
#
# From Windows PowerShell:
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/path/to/stochastic/setup_rocm_wsl.sh system
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/path/to/stochastic/setup_rocm_wsl.sh venv
#
set -euo pipefail

ROCM_VERSION="7.2"
PYTORCH_VERSION="2.9.1"
VENV_PATH="${STOCHASTIC_VENV:-$HOME/.venvs/stochastic-rocm}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_system_rocm() {
    if [[ "$(id -u)" -ne 0 ]]; then
        echo "The system phase must run as root." >&2
        exit 1
    fi

    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y ca-certificates wget python3.12-venv python3-pip

    local setup_dir
    setup_dir="$(mktemp -d /tmp/stochastic-rocm-setup.XXXXXX)"
    case "$setup_dir" in
        /tmp/stochastic-rocm-setup.*) ;;
        *) echo "Unexpected temporary directory: $setup_dir" >&2; exit 1 ;;
    esac
    trap 'rm -rf -- "$setup_dir"' RETURN

    wget -O "$setup_dir/amdgpu-install.deb" \
        "https://repo.radeon.com/amdgpu-install/7.2/ubuntu/noble/amdgpu-install_7.2.70200-1_all.deb"
    apt-get install -y "$setup_dir/amdgpu-install.deb"
    amdgpu-install -y --usecase=wsl,rocm --no-dkms

    echo "ROCm system packages installed."
    rocminfo | grep -E "Name:|Marketing Name:" | head -20 || true
}

install_project_venv() {
    if [[ "$(id -u)" -eq 0 ]]; then
        echo "The venv phase must run as the normal WSL user." >&2
        exit 1
    fi
    if [[ ! -x /opt/rocm/bin/rocminfo ]]; then
        echo "ROCm is not installed; run the system phase first." >&2
        exit 1
    fi

    python3 -m venv "$VENV_PATH"
    local python="$VENV_PATH/bin/python"
    "$python" -m pip install --upgrade pip wheel
    "$python" -m pip install "numpy==1.26.4"

    local wheel_dir="$HOME/.cache/rocm-wheels/$ROCM_VERSION"
    local torch_wheel="$wheel_dir/torch-2.9.1+rocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl"
    local torchvision_wheel="$wheel_dir/torchvision-0.24.0+rocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl"
    local torchaudio_wheel="$wheel_dir/torchaudio-2.9.0+rocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl"
    local triton_wheel="$wheel_dir/triton-3.5.1+rocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl"
    mkdir -p "$wheel_dir"
    wget --continue -O "$torch_wheel" \
        "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl"
    wget --continue -O "$torchvision_wheel" \
        "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl"
    wget --continue -O "$torchaudio_wheel" \
        "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchaudio-2.9.0%2Brocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl"
    wget --continue -O "$triton_wheel" \
        "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/triton-3.5.1%2Brocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl"

    "$python" -m pip install \
        "$torch_wheel" \
        "$torchvision_wheel" \
        "$torchaudio_wheel" \
        "$triton_wheel"

    # WSL must use the HSA runtime installed under /opt/rocm rather than the
    # runtime bundled in the PyTorch wheel.
    local torch_lib
    torch_lib="$("$python" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
    case "$torch_lib" in
        "$VENV_PATH"/*/site-packages/torch/lib) ;;
        *) echo "Refusing to modify unexpected torch library path: $torch_lib" >&2; exit 1 ;;
    esac
    find "$torch_lib" -maxdepth 1 -type f -name "libhsa-runtime64.so*" -delete
    find "$torch_lib" -maxdepth 1 -type l -name "libhsa-runtime64.so*" -delete

    # nanochat's current pyproject uses automatic package discovery despite
    # having multiple top-level directories, so editable installation fails.
    # Install its declared runtime dependencies and use the source via
    # PYTHONPATH instead.
    "$python" -m pip install \
        "numpy==1.26.4" \
        "datasets>=4.0.0" \
        "fastapi>=0.117.1" \
        "ipykernel>=7.1.0" \
        "kernels>=0.11.7" \
        "matplotlib>=3.10.8" \
        "psutil>=7.1.0" \
        "python-dotenv>=1.2.1" \
        "regex>=2025.9.1" \
        "rustbpe>=0.1.0" \
        "scipy>=1.15.3,<1.17" \
        "setuptools>=80.9.0" \
        "tabulate>=0.9.0" \
        "tiktoken>=0.11.0" \
        "tokenizers>=0.22.0" \
        "transformers>=4.57.3" \
        "uvicorn>=0.36.0" \
        "wandb>=0.21.3" \
        "zstandard>=0.25.0" \
        "accelerate>=1.0.0" \
        "pytest>=8.0.0"

    echo "Project environment installed at $VENV_PATH"
    "$python" - <<'PY'
import torch
print("torch:", torch.__version__)
print("ROCm:", torch.version.hip)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    y = x @ x
    torch.cuda.synchronize()
    print("GPU matrix multiply:", tuple(y.shape), y.dtype)
PY
}

case "${1:-}" in
    system) install_system_rocm ;;
    venv) install_project_venv ;;
    *)
        echo "Usage: $0 system|venv" >&2
        exit 2
        ;;
esac
