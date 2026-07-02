"""Convenience runner: train + export to ONNX, then verify and benchmark."""

from __future__ import annotations

import run_onnx
import train_export


def main() -> None:
    print("=" * 60)
    print("Step 1/2: train sklearn models and export to ONNX")
    print("=" * 60)
    train_export.main()

    print()
    print("=" * 60)
    print("Step 2/2: ONNX Runtime inference, parity check, benchmark")
    print("=" * 60)
    run_onnx.main()


if __name__ == "__main__":
    main()
