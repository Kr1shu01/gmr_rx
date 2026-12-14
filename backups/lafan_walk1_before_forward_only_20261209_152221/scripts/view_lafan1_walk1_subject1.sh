#!/usr/bin/env bash
set -euo pipefail
task_gmr_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_json_dir="$task_gmr_root/dataset/json/linglong21/lafan1_walk1_subject1"
exec env MUJOCO_GL=glfw /home/rx01204/miniconda3/envs/gmr/bin/python \
  "$task_gmr_root/scripts/view_amp_json_playlist.py" \
  --xml "$task_gmr_root/assets/LingLong2.1_20261126/LingLong2_1imu_23dof.xml" \
  --motion-files "$task_json_dir/walk_turn.json" "$task_json_dir/backward.json" \
  "$task_json_dir/walk_turn_mirror.json" "$task_json_dir/backward_mirror.json" "$@"
