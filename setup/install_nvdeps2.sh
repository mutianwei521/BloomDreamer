#!/usr/bin/env bash
exec > /root/nvdeps2.log 2>&1
set -x
# full unfiltered requires list
python3 - <<'EOF' > /root/nvdeps/req_all.txt
meta = open('/usr/local/lib/python3.12/dist-packages/'
            'torch-2.10.0+cu128.dist-info/METADATA').read()
import re
for line in meta.splitlines():
    if line.startswith('Requires-Dist:'):
        body = line[len('Requires-Dist:'):].strip()
        if 'platform_machine' in body and 'x86_64' not in body:
            continue
        if 'platform_system' in body and 'Linux' not in body:
            continue
        if 'extra ==' in body:
            continue
        print(body.split(';')[0].strip())
EOF
cat /root/nvdeps/req_all.txt
# download any missing (with deps for the pure-python ones) in parallel
cat /root/nvdeps/req_all.txt | xargs -P 6 -I{} sh -c \
  'python3 -m pip download -q --index-url https://mirrors.aliyun.com/pypi/simple/ -d /root/nvdeps "{}" || echo "FAIL {}"'
ls /root/nvdeps/*.whl | wc -l
# install all from the local dir (nvidia wheels already there)
python3 -m pip install --break-system-packages --no-warn-script-location \
  --no-index --find-links /root/nvdeps \
  /root/torch-2.10.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl 2>&1 | tail -3
python3 -c 'import torch; print("torch", torch.__version__, "cuda:", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'
echo NVDEPS2_RC=$?
