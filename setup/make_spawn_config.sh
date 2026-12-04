#!/usr/bin/env bash
# Create the madine spawn config (boat at lake center = world origin, facing +X).
cat > /root/usv_ws/madine_spawn.yaml <<'EOF'
# WAM-V spawn for the madine world: lake center (world origin), facing +X,
# so the GUI camera at (-12, 0, 6) opens in a stern third-person view.
- model_name: wamv
  model_type: wam-v
  position:
    xyz: [0, 0, 0.5]
    rpy: [0, 0, 0]
EOF
cat /root/usv_ws/madine_spawn.yaml
