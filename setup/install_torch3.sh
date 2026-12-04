#!/usr/bin/env bash
# Resumable torch cu128 wheel download + install. Logs to /root/torch_install.log.
exec > /root/torch_install.log 2>&1
set -x
WHL="torch-2.10.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"
URL="https://mirrors.aliyun.com/pytorch-wheels/cu128/${WHL}"
DEST=/root/torch_cu128.whl
EXPECTED=""
for i in 1 2 3 4 5; do
  EXPECTED=$(curl -sI --max-time 30 "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
  [ -n "$EXPECTED" ] && break
  echo "HEAD attempt $i failed"
  sleep 2
done
echo "expected size: ${EXPECTED:-unknown}"
[ -n "$EXPECTED" ] || exit 1
for i in $(seq 1 80); do
  SZ=$(stat -c%s "$DEST" 2>/dev/null || echo 0)
  [ "$SZ" = "$EXPECTED" ] && break
  curl -L -C - --max-time 600 -o "$DEST" "$URL"
  echo "attempt $i done, size $(stat -c%s "$DEST" 2>/dev/null || echo 0)"
  sleep 2
done
SZ=$(stat -c%s "$DEST")
echo "final size $SZ / $EXPECTED"
[ "$SZ" = "$EXPECTED" ] || { echo SIZE_MISMATCH; exit 1; }
python3 -m pip install --break-system-packages --no-warn-script-location "$DEST" 2>&1 | tail -3
python3 - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    x = torch.randn(2048, 2048, device='cuda')
    import time
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(50):
        x = x @ x
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f'GPU matmul 50x2048^3: {dt:.2f}s ({50*2*2048**3/dt/1e12:.1f} TFLOPS)')
else:
    raise SystemExit('CUDA NOT AVAILABLE')
EOF
echo TORCH3_RC=$?
