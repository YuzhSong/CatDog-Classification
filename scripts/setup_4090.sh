#!/usr/bin/env bash
set -euo pipefail
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
uv_bin="${UV_BIN:-$HOME/.local/bin/uv}"
venv_path="${CATDOG_VENV:-$HOME/.venvs/catdog}"
if [[ ! -x "$venv_path/bin/python" ]]; then
  "$uv_bin" venv --seed --python 3.12 "$venv_path"
fi
"$uv_bin" pip install --python "$venv_path/bin/python" torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match
"$uv_bin" pip install --python "$venv_path/bin/python" -e '.[dev]'
"$venv_path/bin/python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
"$venv_path/bin/python" project.py check
