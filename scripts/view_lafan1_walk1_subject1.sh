#!/usr/bin/env bash
set -euo pipefail
task_gmr_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_dataset=lafan1_walk1_subject1
if [[ "${1:-}" == w1s1 ]]; then
  task_dataset=w1s1
  shift
fi
task_json_dir="$task_gmr_root/dataset/json/linglong21/$task_dataset"
task_group=all
case "${1:-}" in
  all|slow|medium|fast) task_group="$1"; shift ;;
esac
case "$task_group" in
  all) task_groups=(slow medium fast) ;;
  *) task_groups=("$task_group") ;;
esac
task_motion_files=()
for task_selected_group in "${task_groups[@]}"; do
  for task_file in "$task_json_dir/$task_selected_group"/*.json; do
    [[ -f "$task_file" ]] || continue
    task_motion_files+=("$task_file")
  done
done
if [[ ${#task_motion_files[@]} -eq 0 ]]; then
  echo "没有找到 $task_group 档的直行动作文件" >&2
  exit 1
fi
exec env MUJOCO_GL=glfw /home/rx01204/miniconda3/envs/gmr/bin/python \
  "$task_gmr_root/scripts/view_amp_json_playlist.py" \
  --xml "$task_gmr_root/assets/LingLong2.1_20261126/LingLong2_1imu_23dof.xml" \
  --motion-files "${task_motion_files[@]}" "$@"
