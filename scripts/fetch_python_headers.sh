#!/usr/bin/env bash
# Extract the CPython development headers (Python.h, pyconfig.h) into ~/pydev/root without root
# permissions.
#
# torch.compile generates code through Triton, which compiles a small C helper that includes
# Python.h. Ubuntu ships that header in python3.X-dev, normally installed with sudo apt. When
# sudo is not available, apt-get download fetches the same packages for the installed Python
# version and dpkg -x unpacks them into a user folder; scripts/bench_torch.sh then points the C
# compiler at them through CPATH.
#
# Usage: scripts/fetch_python_headers.sh
set -euo pipefail

python_version="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
target_root="${HOME}/pydev/root"

if [[ -f "${target_root}/usr/include/python${python_version}/Python.h" ]]; then
  echo "headers for Python ${python_version} already in ${target_root}"
  exit 0
fi

download_dir="$(mktemp -d)"
trap 'rm -rf "${download_dir}"' EXIT
(cd "${download_dir}" && apt-get download "python${python_version}-dev" "libpython${python_version}-dev")
for package in "${download_dir}"/*.deb; do
  dpkg -x "${package}" "${target_root}"
done
echo "extracted Python ${python_version} headers into ${target_root}"
