"""Step 1 - Bronze layer.

Land every row of every CFPB zip as Parquet, exactly as published (all text),
plus three lineage columns: which file it came from, when we loaded it and a
hash of the row. Nothing is filtered or fixed here, so any later step can be
re-run from bronze without downloading again.
"""
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from datetime import datetime, timezone

import duckdb

from config import BRONZE_DIR, RAW_DIR, REPORTS_DIR


def md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_zip(con, zip_path, tmp_dir):
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{zip_path.name}: expected 1 CSV, found {members}")
        csv_path = z.extract(members[0], tmp_dir)

    out = BRONZE_DIR / (zip_path.stem + ".parquet")
    loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute(f"""
        COPY (
            SELECT *,
                   '{zip_path.name}'      AS _source_file,
                   TIMESTAMP '{loaded_at[:19]}' AS _loaded_at_utc,
                   md5(concat_ws('|', COLUMNS(*))) AS _row_hash
            FROM read_csv('{csv_path}', header = true, all_varchar = true,
                          quote = '"', escape = '"', strict_mode = true)
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
    """)
    rows = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    return {
        "zip": zip_path.name,
        "zip_md5": md5(zip_path),
        "zip_mb": round(zip_path.stat().st_size / 1e6, 1),
        "csv_mb": round((tmp_dir / members[0]).stat().st_size / 1e6, 1),
        "parquet_mb": round(out.stat().st_size / 1e6, 1),
        "rows": rows,
        "loaded_at_utc": loaded_at,
    }


def main():
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    zips = sorted(RAW_DIR.glob("CCDB_Export_*.zip"))
    if not zips:
        raise SystemExit(f"No CCDB_Export_*.zip files in {RAW_DIR}. See README > Get the data.")

    con = duckdb.connect()
    manifest = []
    tmp = tempfile.mkdtemp()
    try:
        for z in zips:
            t0 = time.time()
            entry = ingest_zip(con, z, tmp_dir=Path(tmp))
            entry["seconds"] = round(time.time() - t0, 1)
            manifest.append(entry)
            print(f"bronze  {z.name}: {entry['rows']:,} rows, "
                  f"{entry['csv_mb']} MB csv -> {entry['parquet_mb']} MB parquet")
            for f in Path(tmp).glob("*.csv"):
                f.unlink()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    (REPORTS_DIR / "bronze_manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(m["rows"] for m in manifest)
    print(f"bronze  total {total:,} rows from {len(manifest)} files")


if __name__ == "__main__":
    main()
