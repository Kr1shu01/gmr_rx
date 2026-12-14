#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Add a constant offset to one joint in a linglong2 22-DoF motion JSON.

Only the joint position column changes. A constant bias has zero derivative,
so joint velocity is left as-is. Root, feet, and the other joints stay put.

Edit JOINT_OFFSET_DEG below, then run:

    python util_func/loong_linglong2_json_joint_offset.py \\
        -i dataset/json/linglong2_xing/Xing002_walk.json \\
        -o dataset/json/linglong2_xing/walk1_fixed.json

waist_pitch is not sign-flipped by the mirror script, so the same degree
value applies to the mirror file. Positive waist_pitch leans the chest forward.
"""

import argparse
import json
import math

# ====== 配置区：在这里改加到关节上的角度（度）======
# 正数：waist_pitch 上身往前倾。下面两个数是把均值拉到 0 时用过的全量：
#   Xing002_walk  -> walk1_fixed : +5.391
#   Xing004_walk2 -> walk2_fixed : +8.509
JOINT_OFFSET_DEG = {
    "waist_pitch": 5.391,
}
# ====== 配置区 end ======

POS_SIZE = 3
ROT_SIZE = 4
JOINT_POS_SIZE = 22
JOINT_POS_START = POS_SIZE + ROT_SIZE  # 7

JOINT_NAMES = [
    "left_hip_pitch",       # 0
    "left_hip_roll",        # 1
    "left_hip_yaw",         # 2
    "left_knee",            # 3
    "left_ankle_pitch",     # 4
    "left_ankle_roll",      # 5
    "right_hip_pitch",      # 6
    "right_hip_roll",       # 7
    "right_hip_yaw",        # 8
    "right_knee",           # 9
    "right_ankle_pitch",    # 10
    "right_ankle_roll",     # 11
    "waist_yaw",            # 12
    "waist_pitch",          # 13
    "left_shoulder_pitch",  # 14
    "left_shoulder_roll",   # 15
    "left_shoulder_yaw",    # 16
    "left_elbow",           # 17
    "right_shoulder_pitch", # 18
    "right_shoulder_roll",  # 19
    "right_shoulder_yaw",   # 20
    "right_elbow",          # 21
]


def joint_index(name_or_index):
    text = str(name_or_index)
    if text.isdigit():
        idx = int(text)
    else:
        if text not in JOINT_NAMES:
            known = ", ".join(JOINT_NAMES)
            raise SystemExit(f"unknown joint {text!r}. names: {known}")
        idx = JOINT_NAMES.index(text)
    if not 0 <= idx < JOINT_POS_SIZE:
        raise SystemExit(f"joint index {idx} out of range 0..{JOINT_POS_SIZE - 1}")
    return idx


def mean(values):
    return sum(values) / len(values)


def dumps_one_line_frames(data):
    header_keys = [k for k in data.keys() if k != "Frames"]
    lines = ["{"]
    for k in header_keys:
        lines.append(f'  "{k}": {json.dumps(data[k], ensure_ascii=False)},')
    lines.append('  "Frames": [')
    frames = data["Frames"]
    for i, fr in enumerate(frames):
        fr_str = "[" + ", ".join(f"{x:.6g}" for x in fr) + "]"
        comma = "," if i < len(frames) - 1 else ""
        lines.append(f"    {fr_str}{comma}")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add a constant degree offset to one linglong2 joint in a motion JSON."
    )
    parser.add_argument("--in_path", "-i", required=True, help="input motion JSON")
    parser.add_argument("--out_path", "-o", required=True, help="output motion JSON (does not overwrite -i)")
    parser.add_argument(
        "--joint",
        default=None,
        help="joint name or index. default: every key in JOINT_OFFSET_DEG",
    )
    parser.add_argument(
        "--deg",
        type=float,
        default=None,
        help="offset in degrees. overrides JOINT_OFFSET_DEG for --joint",
    )
    parser.add_argument(
        "--cancel-mean",
        action="store_true",
        help="ignore the configured degrees and add -mean, so the joint average becomes 0",
    )
    return parser.parse_args()


def offsets_to_apply(args):
    if args.joint is not None:
        if args.deg is None and not args.cancel_mean:
            name = args.joint
            if name not in JOINT_OFFSET_DEG:
                raise SystemExit(f"--joint {name} has no entry in JOINT_OFFSET_DEG; pass --deg")
            return {joint_index(name): float(JOINT_OFFSET_DEG[name])}
        return {joint_index(args.joint): None if args.cancel_mean else float(args.deg)}

    if args.deg is not None:
        raise SystemExit("--deg needs --joint")

    if not JOINT_OFFSET_DEG:
        raise SystemExit("JOINT_OFFSET_DEG is empty")
    return {joint_index(name): float(deg) for name, deg in JOINT_OFFSET_DEG.items()}


def main():
    args = parse_args()
    if args.in_path == args.out_path:
        raise SystemExit("refusing to overwrite the input; pick a different -o")

    planned = offsets_to_apply(args)
    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("Frames") or []
    if not frames:
        raise SystemExit("JSON has no Frames")

    columns = {}
    for idx in planned:
        col = JOINT_POS_START + idx
        series = []
        for fr in frames:
            if len(fr) <= col:
                raise SystemExit(f"frame width {len(fr)} has no joint column {col}")
            series.append(float(fr[col]))
        columns[idx] = series

    applied = {}
    for idx, deg in planned.items():
        if args.cancel_mean or deg is None:
            deg = -math.degrees(mean(columns[idx]))
        applied[idx] = deg

    out_frames = []
    for row_i, fr in enumerate(frames):
        row = [float(v) for v in fr]
        for idx, deg in applied.items():
            row[JOINT_POS_START + idx] = columns[idx][row_i] + math.radians(deg)
        out_frames.append(row)

    data["Frames"] = out_frames
    with open(args.out_path, "w", encoding="utf-8") as f:
        f.write(dumps_one_line_frames(data))
        f.write("\n")

    for idx, deg in applied.items():
        before = math.degrees(mean(columns[idx]))
        after = before + deg
        print(
            f"{JOINT_NAMES[idx]} (col {JOINT_POS_START + idx}): "
            f"add {deg:+.3f} deg, mean {before:+.3f} -> {after:+.3f} deg, "
            f"frames {len(out_frames)}"
        )
    print(f"wrote {args.out_path}")


if __name__ == "__main__":
    main()
