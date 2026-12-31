"""Read daily flow at seven places from the public GEOGLOWS archive. Takes a few minutes."""

from pathlib import Path

import numpy as np
import pandas as pd
import zarr

ARCHIVE = "https://geoglows-v2.s3.us-west-2.amazonaws.com/retrospective/daily.zarr"
RIVERS = {"surakarta": 510146948, "sragen": 510112536, "madiun": 510148334, "ngawi": 510146937,
          "cepu": 510192326, "bojonegoro": 510196455, "babat": 510184066}  # numbers of the river pieces

if __name__ == "__main__":
    archive = zarr.open_consolidated(ARCHIVE, mode="r")
    numbers = archive["river_id"][:]
    days = pd.Timestamp("1940-01-01") + pd.to_timedelta(archive["time"][:], unit="s")
    flow = pd.DataFrame({name: archive["Q"][:, int(np.flatnonzero(numbers == number)[0])]
                         for name, number in RIVERS.items()}, index=pd.Index(days, name="date"))
    flow.round(1).astype("float32").to_parquet(Path(__file__).resolve().parents[1] / "data" / "flow.parquet")
