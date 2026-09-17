import argparse
import glob
import os

import h5py


def main():
    parser = argparse.ArgumentParser(
        description="Extract config parameters from run files."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default="results",
        help="Base directory to search for data.h5 files.",
    )
    args = parser.parse_args()

    h5_files = glob.glob(os.path.join(args.dir, "**", "data.h5"), recursive=True)

    if not h5_files:
        print(f"No HDF5 files found in {args.dir}.")
        return

    for h5_path in h5_files:
        dir_name = os.path.dirname(h5_path)
        print(f"\n{'=' * 60}")
        print(f"Run Directory: {dir_name}")
        print(f"{'=' * 60}")

        try:
            with h5py.File(h5_path, "r") as f:
                if not f.attrs:
                    print("  No configuration attributes found.")
                    continue

                for key, value in sorted(f.attrs.items()):
                    # Format byte strings to standard strings if necessary
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    print(f"  {key:<25} : {value}")

        except OSError as e:
            print(
                "  [ERROR] CORRUPTED FILE: Simulation crashed or was killed mid-write."
            )
            print(f"  [DETAILS] {e}")
        except Exception as e:
            print(f"  [ERROR] Unhandled exception reading file: {e}")


if __name__ == "__main__":
    main()
