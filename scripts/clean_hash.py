import argparse
import os
import sys

import h5py

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.cli import generate_context_aware_hash  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recompute run-dir hashes from data.h5 attrs using the current "
            "generate_context_aware_hash scheme."
        )
    )
    parser.add_argument(
        "--base_path",
        type=str,
        default="results/impact",
        help="Scenario directory containing run_* folders.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Rename directories; without this flag only show what would happen.",
    )
    args = parser.parse_args()

    base_path = args.base_path
    fallback_scenario = "impact"

    if not os.path.isdir(base_path):
        print(f"[ERROR] Base path not found: {base_path}")
        return

    # Find all run directories
    dirs_to_update = [
        d
        for d in os.listdir(base_path)
        if d.startswith("run_") and os.path.isdir(os.path.join(base_path, d))
    ]

    for d in dirs_to_update:
        target_dir = os.path.join(base_path, d)
        h5_path = os.path.join(target_dir, "data.h5")

        if not os.path.isfile(h5_path):
            continue

        try:
            with h5py.File(h5_path, "r+" if args.apply else "r") as f:
                # 1. Backfill HDF5 Attributes (only with --apply)
                if args.apply:
                    if "sim_initial_gap" not in f.attrs:
                        f.attrs["sim_initial_gap"] = 0.1
                    if "phys_prescribed_v" not in f.attrs:
                        f.attrs["phys_prescribed_v"] = 0.0

                # 2. Extract for hashing
                args_dict = {}
                for k, v in f.attrs.items():
                    # Convert bytes to string, and numpy scalars to native python types
                    if isinstance(v, bytes):
                        val = v.decode("utf-8")
                    elif hasattr(v, "item"):
                        val = v.item()  # Converts np.int64 to int, np.float64 to float
                    else:
                        val = v

                    clean_key = k.split("_", 1)[1] if "_" in k else k
                    args_dict[clean_key] = val

                if "scenario" not in args_dict:
                    args_dict["scenario"] = fallback_scenario

                attrs_args = argparse.Namespace(**args_dict)

                # 3. Calculate new hash
                new_hash = generate_context_aware_hash(attrs_args)
                new_dir_name = f"run_{new_hash}"

            # 4. Rename (only with --apply)
            new_dir_path = os.path.join(base_path, new_dir_name)
            if target_dir == new_dir_path:
                print(f"[UNCHANGED] {d}")
            elif args.apply:
                os.rename(target_dir, new_dir_path)
                print(f"[RENAMED] {d} -> {new_dir_name}")
            else:
                print(f"[DRY-RUN] would rename {d} -> {new_dir_name}")

        except Exception as e:
            print(f"[ERROR] Failed {d}: {e}")


if __name__ == "__main__":
    main()
