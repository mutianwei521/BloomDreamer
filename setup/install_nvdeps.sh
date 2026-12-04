#!/usr/bin/env bash
exec > /root/nvdeps.log 2>&1
set -x
mkdir -p /root/nvdeps && cd /root/nvdeps
# 1) extract pinned external deps from the installed torch METADATA
python3 - <<'EOF' > /root/nvdeps/pkgs.txt
import re
meta = open('/usr/local/lib/python3.12/dist-packages/'
            'torch-2.10.0+cu128.dist-info/METADATA').read()
for line in meta.splitlines():
    if line.startswith('Requires-Dist:'):
        body = line[len('Requires-Dist:'):].strip()
        if 'extra ==' in body or 'platform_machine' in body:
            # keep linux x86_64 / no-marker variants only
            if 'platform_machine' in body and 'x86_64' not in body:
                continue
        m = re.match(r'([A-Za-z0-9_.-]+)\s*(\[[^]]*\])?\s*([=<>!~].*)?$', body.split(';')[0].strip())
        if not m:
            continue
        name, _, spec = m.groups()
        if name.lower().startswith(('nvidia', 'triton', 'sympy', 'networkx',
                                    'jinja2', 'fsspec', 'filelock',
                                    'typing-extensions', 'setuptools')):
            print(f'{name}{spec or ""}')
EOF
sort -u /root/nvdeps/pkgs.txt | tee /root/nvdeps/pkgs_final.txt
# 2) parallel download (each pip gets its own proxy connection)
cat /root/nvdeps/pkgs_final.txt | xargs -P 8 -I{} sh -c \
  'python3 -m pip download --no-deps -q --index-url https://mirrors.aliyun.com/pypi/simple/ -d /root/nvdeps "{}" || echo "FAIL {}"'
ls /root/nvdeps/*.whl | wc -l
du -sh /root/nvdeps
# 3) install everything locally
python3 -m pip install --break-system-packages --no-warn-script-location \
  --no-index --find-links /root/nvdeps \
  /root/torch-2.10.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl 2>&1 | tail -2
python3 -c 'import torch; print("torch", torch.__version__, "cuda:", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'
echo NVDEPS_RC=$?
