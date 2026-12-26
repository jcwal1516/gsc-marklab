"""Writes the files that `files_from_other_writers_are_read` checks.

Usage: write.py [pyarrow] [polars] [duckdb]. Last run with pyarrow 21.0.0, polars 1.33.1 and
duckdb 2.0.1.
"""

import datetime
import pathlib
import sys

import pyarrow as pa
import pyarrow.parquet as pq

here = pathlib.Path(__file__).parent
rows = range(300)
cells = pa.table(
    {
        "id": [f"cell-{row:04}" for row in rows],
        "stage": [["I", "II", "III"][row % 3] for row in rows],
        "count": pa.array([None if row % 10 == 3 else row * 7 - 1000 for row in rows], pa.int64()),
        "weight": [row / 8 for row in rows],
        "flag": [None if row % 10 == 3 else row % 3 == 0 for row in rows],
        "day": [datetime.date(2026, 1, 1) + datetime.timedelta(row) for row in rows],
        "tags": [["a"] * (row % 4) for row in rows],
    }
)
if "pyarrow" in sys.argv:
    pq.write_table(cells, here / "pyarrow-snappy.parquet", compression="snappy", row_group_size=170)
    pq.write_table(
        cells,
        here / "pyarrow-delta-gzip.parquet",
        compression="gzip",
        data_page_version="2.0",
        use_dictionary=False,
        column_encoding={
            "id": "DELTA_BYTE_ARRAY",
            "stage": "DELTA_LENGTH_BYTE_ARRAY",
            "count": "DELTA_BINARY_PACKED",
            "weight": "BYTE_STREAM_SPLIT",
            "flag": "RLE",
        },
    )
if "polars" in sys.argv:
    import polars

    polars.from_arrow(cells).write_parquet(here / "polars-zstd.parquet", compression="zstd")
if "duckdb" in sys.argv:
    import duckdb

    path = here / "duckdb-brotli.parquet"
    duckdb.sql(f"copy (from cells) to '{path}' (compression brotli, parquet_version v2)")
