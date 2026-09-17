import glob
import os

import h5py


def main():
    # Adjust to your target directory
    base_dir = "results/leidenfrost"

    run_folders = glob.glob(os.path.join(base_dir, "run_*"))
    if not run_folders:
        print(f"[ERROR] No run folders found in {base_dir}")
        return

    # Sort alphabetically/numerically for cleaner output
    for folder in sorted(run_folders):
        h5_path = os.path.join(folder, "data.h5")
        if not os.path.exists(h5_path):
            print(f"\n--- {os.path.basename(folder)} (MISSING data.h5) ---")
            continue

        print(f"\n=== {os.path.basename(folder)} ===")
        try:
            with h5py.File(h5_path, "r") as f:
                if not f.attrs:
                    print("  No configuration attributes found.")
                    continue

                # Extract, decode, and sort attributes for readability
                configs = {}
                for key, val in f.attrs.items():
                    if isinstance(val, bytes):
                        val = val.decode("utf-8")
                    # Handle arrays/lists gracefully if any were saved to attrs
                    elif hasattr(val, "shape") and val.shape != ():
                        val = f"<Array shape {val.shape}>"
                    configs[key] = val

                # Print sorted by key length or alphabetically
                for key in sorted(configs.keys()):
                    print(f"{key.ljust(25)} : {configs[key]}")

        except Exception as e:
            print(f"[SKIP] Failed to read {os.path.basename(folder)}: {e}")


if __name__ == "__main__":
    main()
