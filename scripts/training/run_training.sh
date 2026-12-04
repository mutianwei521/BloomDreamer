#!/usr/bin/env bash
# Step 5: Dual-RSSM training on GPU (assumes torch cu128 installed + dataset).
set -x
WHL=/root/torch_cu128.whl
if ! python3 -c 'import torch' 2>/dev/null; then
  python3 -m zipfile -t "$WHL" && echo "zip OK"
  python3 -m pip install --break-system-packages --no-warn-script-location "$WHL" 2>&1 | tail -2
fi
python3 - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA NOT AVAILABLE'
print('device:', torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device='cuda')
import time
torch.cuda.synchronize(); t0 = time.time()
for _ in range(50):
    x = x @ x
torch.cuda.synchronize()
dt = time.time() - t0
print(f'GPU matmul: {dt:.2f}s ({50*2*2048**3/dt/1e12:.1f} TFLOPS)')
EOF
echo "=== training dual rssm ==="
mkdir -p /root/dual_rssm_data
cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/train_dual_rssm.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 900 python3 train_dual_rssm.py --data /root/dual_rssm_data/dataset.npz \
  --epochs 150 --seq-len 32 --batch 16 --device cuda
echo "TRAIN_RC=$?"
echo "=== GPU snapshot during idle (for the record) ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv 2>/dev/null | head -2
echo TRAINING_DONE
