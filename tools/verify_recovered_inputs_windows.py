"""Run the frozen verifier using LF for its in-memory CSV hash on Windows."""

from pathlib import Path
import runpy
from unittest.mock import patch

import pandas as pd


VERIFIER = Path(__file__).resolve().parents[1] / "archives/main/scripts/verify_recovered_inputs.py"


def main():
    to_csv = pd.DataFrame.to_csv

    def to_csv_with_lf(frame, path_or_buf=None, **kwargs):
        if path_or_buf is None and kwargs.get("lineterminator") is None:
            kwargs["lineterminator"] = "\n"
        return to_csv(frame, path_or_buf, **kwargs)

    # The verifier hashes its in-memory serialization using the archived LF format.
    with patch.object(pd.DataFrame, "to_csv", to_csv_with_lf):
        runpy.run_path(str(VERIFIER), run_name="__main__")


if __name__ == "__main__":
    main()
