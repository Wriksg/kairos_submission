"""Fetch and publish the latest verified Maharashtra WRD storage snapshot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Support running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.reservoir_storage_updater import update_snapshot


def main() -> int:
    try:
        result = update_snapshot()
    except Exception as exc:
        print(f"WRD STORAGE UPDATE FAILED: {exc}", file=sys.stderr)
        return 1

    print("WRD STORAGE UPDATE SUCCEEDED")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
