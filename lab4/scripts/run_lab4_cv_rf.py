from __future__ import annotations

import argparse
import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
LAB4_ROOT = THIS_FILE.parents[1]
PYTHON_DIR = LAB4_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from cv_utils_rf import (  # noqa: E402
    ALL_FEATURES,
    describe_setup,
    prepare_binary_data,
    run_cv_parallel,
    run_cv_sequential,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run manual 3-fold CV for Lab 4 using random forest.")
    parser.add_argument("--mode", choices=["sequential", "parallel"], required=True)
    parser.add_argument("--data-dir", default=str(LAB4_ROOT / "data"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    df = prepare_binary_data(data_dir=data_dir, feature_cols=ALL_FEATURES)

    print("=" * 72)
    print("LAB 4 MANUAL CROSS-VALIDATION RUN (RANDOM FOREST)")
    print("=" * 72)
    print(describe_setup())
    print(f"Data directory: {data_dir}")
    print(f"Mode: {args.mode}")
    print(f"Rows used (confident labels only): {len(df)}")
    print()

    if args.mode == "sequential":
        fold_results, mean_err, var_err, runtime = run_cv_sequential(df, ALL_FEATURES)
    else:
        fold_results, mean_err, var_err, runtime = run_cv_parallel(df, ALL_FEATURES, max_workers=args.workers)

    print("Fold-wise results:")
    print(fold_results.to_string(index=False))
    print()
    print(f"Mean CV error: {mean_err:.8f}")
    print(f"Variance of CV errors: {var_err:.8f}")
    print(f"Runtime (seconds): {runtime:.8f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
