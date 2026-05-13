"""
Extract keyframe information from MAGICIAN LMDB trajectories.
"""

import argparse
import json
import os
import pickle
from collections import defaultdict

import lmdb
import numpy as np


def load_from_lmdb(lmdb_env, key):
    with lmdb_env.begin() as txn:
        serialized_data = txn.get(key.encode("utf-8"))
        if serialized_data is None:
            return None
        return pickle.loads(serialized_data)


def squeeze_pose_array(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    return arr


def compute_milestones(coverage, fractions):
    start_cov = float(coverage[0])
    end_cov = float(coverage[-1])
    total_gain = end_cov - start_cov
    milestones = []

    if total_gain <= 0:
        for fraction in fractions:
            milestones.append(
                {
                    "fraction": fraction,
                    "frame_idx": 0,
                    "coverage": start_cov,
                }
            )
        return milestones

    for fraction in fractions:
        target_cov = start_cov + total_gain * fraction
        frame_idx = int(np.argmax(coverage >= target_cov))
        milestones.append(
            {
                "fraction": fraction,
                "frame_idx": frame_idx,
                "coverage": float(coverage[frame_idx]),
            }
        )
    return milestones


def compute_keyframes(coverage, x_history, v_history, top_k):
    coverage = np.asarray(coverage, dtype=np.float64)
    x_history = squeeze_pose_array(x_history)
    v_history = squeeze_pose_array(v_history)

    if len(coverage) < 2:
        return {
            "top_gain_keyframes": [],
            "milestones": compute_milestones(coverage, [0.25, 0.5, 0.75, 0.9]),
            "trajectory_length": int(len(coverage)),
            "start_coverage": float(coverage[0]) if len(coverage) else 0.0,
            "final_coverage": float(coverage[-1]) if len(coverage) else 0.0,
            "total_gain": 0.0,
        }

    gains = np.diff(coverage)
    top_indices = np.argsort(gains)[::-1][:top_k]

    keyframes = []
    for gain_rank, gain_idx in enumerate(top_indices, start=1):
        frame_idx = int(gain_idx + 1)
        keyframes.append(
            {
                "rank": gain_rank,
                "frame_idx": frame_idx,
                "coverage": float(coverage[frame_idx]),
                "gain_from_previous": float(gains[gain_idx]),
                "position": np.asarray(x_history[frame_idx]).tolist(),
                "view_direction": np.asarray(v_history[frame_idx]).tolist(),
            }
        )

    return {
        "top_gain_keyframes": keyframes,
        "milestones": compute_milestones(coverage, [0.25, 0.5, 0.75, 0.9]),
        "trajectory_length": int(len(coverage)),
        "start_coverage": float(coverage[0]),
        "final_coverage": float(coverage[-1]),
        "total_gain": float(coverage[-1] - coverage[0]),
    }


def analyze_lmdb(lmdb_dir, top_k):
    lmdb_env = lmdb.open(lmdb_dir, readonly=True, lock=False)
    grouped = defaultdict(dict)

    with lmdb_env.begin() as txn:
        cursor = txn.cursor()
        for key, _ in cursor:
            key_str = key.decode("utf-8")
            parts = key_str.split("/")
            if len(parts) != 2:
                continue
            scene_name, traj_idx = parts[0], int(parts[1])
            grouped[scene_name][traj_idx] = load_from_lmdb(lmdb_env, key_str)

    lmdb_env.close()

    results = {}
    for scene_name in sorted(grouped):
        results[scene_name] = {}
        for traj_idx in sorted(grouped[scene_name]):
            data = grouped[scene_name][traj_idx]
            if data is None:
                continue
            results[scene_name][str(traj_idx)] = compute_keyframes(
                coverage=data["coverage"],
                x_history=data["X_cam_history"],
                v_history=data["V_cam_history"],
                top_k=top_k,
            )
    return results


def print_summary(results):
    for scene_name, trajectories in results.items():
        print(f"\nScene: {scene_name}")
        for traj_idx, info in trajectories.items():
            print(
                f"  Traj {traj_idx}: final_cov={info['final_coverage']:.4f}, "
                f"total_gain={info['total_gain']:.4f}, frames={info['trajectory_length']}"
            )
            for item in info["top_gain_keyframes"]:
                print(
                    f"    Top{item['rank']}: frame={item['frame_idx']}, "
                    f"gain={item['gain_from_previous']:.4f}, cov={item['coverage']:.4f}"
                )


def main():
    parser = argparse.ArgumentParser(description="Analyze MAGICIAN keyframes from LMDB")
    parser.add_argument(
        "--lmdb_dir",
        type=str,
        default="results/scene_exploration/magician_lmdb",
        help="Path to LMDB directory",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of highest-gain keyframes to report per trajectory",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="Optional output JSON path",
    )
    args = parser.parse_args()

    results = analyze_lmdb(args.lmdb_dir, args.top_k)
    print_summary(results)

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON summary to {args.output_json}")


if __name__ == "__main__":
    main()

