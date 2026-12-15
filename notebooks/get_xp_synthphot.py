# get_xp_synthphot.py -- DR4 xp_continuous_mean_spectrum for the source_ids in DESI_Kilic_DZs_GaiaDR4_XP.parquet,
# saved with every column GaiaXPy needs (incl. coefficient correlations), then (optionally)
# GaiaXPy synthetic photometry.
# Run on the Gaia BinderHub:   python get_xp_synthphot.py
#
# Only ONE table is read (xp_continuous_mean_spectrum), so there are no column-name clashes:
# the output keeps the standard Gaia names (bp_coefficients, bp_coefficient_correlations, ...).

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table

# ---------------- settings ----------------
IN_TABLE = Path("DESI_Kilic_DZs_GaiaDR4_XP.parquet")   # <-- your table (.fits, .parquet or .csv)
SOURCE_ID_COL = "source_id"            # the DR4 source_id (NOT source_id_1 / source_id_2 / dr3_source_id)
TAG = "DESI_Kilic_DZs"                 # prefix for output files
OUT_SPECTRA = Path(f"{TAG}_xpspec_dr4.parquet")      # GaiaXPy-ready spectra
OUT_PHOT = Path(f"{TAG}_synthphot_dr4.parquet")      # synthetic photometry (+ your columns)

TEST_N = None                          # e.g. 50 to test on the first 50 rows, None = everything
RUN_GAIAXPY = True                     # False = only download the spectra
SYSTEMS = ["DR4_JKC", "DR4_SDSS", "DR4_PanSTARRS1"]   # names from PhotometricSystem.get_available_systems()["dr4"]
RELEASE = "dr4"

TABLE_NAME = "xp_continuous_mean_spectrum"
TABLE_DIR = None                       # set by hand (".../data") if the automatic search fails
GAIA_ROOTS = [Path.home() / "data" / "gaia" / "dr4", Path.home() / "gaia" / "dr4",
              Path("/gaia/dr4"), Path.home() / "data"]

N_CPUS = 1                             # cores you're allowed to use (shared compute, be polite)
N_THREADS = 8                          # files read at once (mostly I/O wait)
# ------------------------------------------

pa.set_cpu_count(N_CPUS)
I64_MIN, I64_MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max
BASE = "0123456789AB"


def find_table_dir(table):
    """Look for a folder called like `table` (ignoring case/underscores) under the Gaia roots."""
    norm = table.replace("_", "").lower()
    seen = []
    for root in GAIA_ROOTS:
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for cur, dirs, _ in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith("region=")
                       and len(Path(cur, d).parts) - base_depth <= 4]
            for d in dirs:
                if "xp" in d.lower():
                    seen.append(str(Path(cur, d)))
                if d.replace("_", "").lower() == norm:
                    p = Path(cur, d)
                    return p / "data" if (p / "data").is_dir() else p
    raise FileNotFoundError(f"could not find a folder for {table}. XP-like folders seen: "
                            f"{seen or 'none'}. Set TABLE_DIR by hand (run `ls /gaia/dr4`).")


def parallel(fn, items, label):
    items = list(items)
    out = [None] * len(items)
    every = max(1, len(items) // 10)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(N_THREADS) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for k, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            if k % every == 0 or k == len(items):
                print(f"  {label}: {k:,}/{len(items):,} in {time.perf_counter() - t0:.1f} s")
    return out


def footer_stats(path, key):
    md = pq.read_metadata(path)
    kj = [md.schema.column(j).path for j in range(md.num_columns)].index(key)
    mins = np.full(md.num_row_groups, I64_MIN, np.int64)
    maxs = np.full(md.num_row_groups, I64_MAX, np.int64)
    for i in range(md.num_row_groups):
        st = md.row_group(i).column(kj).statistics
        if st is not None and st.has_min_max:
            mins[i], maxs[i] = st.min, st.max
    return mins, maxs


def hits(ids_sorted, mins, maxs):
    return np.searchsorted(ids_sorted, maxs, "right") > np.searchsorted(ids_sorted, mins, "left")


def fetch(files, ids, key, columns):
    """Read only the row groups that can contain `ids`, keep the matching rows."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))

    def work(path):
        mins, maxs = footer_stats(path, key)
        rgs = np.flatnonzero(hits(ids, mins, maxs)).tolist()
        if not rgs:
            return None, 0
        t = pq.ParquetFile(path).read_row_groups(rgs, columns=columns).select(columns)
        k = t[key].to_numpy(zero_copy_only=False).astype(np.int64)
        pos = np.minimum(np.searchsorted(ids, k), len(ids) - 1)
        return t.filter(pa.array(ids[pos] == k)), len(rgs)

    res = parallel(work, files, "files")
    pieces = [t for t, _ in res if t is not None and t.num_rows]
    print(f"  read {sum(n for _, n in res):,} row groups from {len(files):,} files")
    return pa.concat_tables(pieces, promote_options="default") if pieces else None


def region_files(data_dir, source_ids):
    """Files holding these source_ids. If the table is split into region=... folders (by HEALPix
    of source_id) only the needed folders are listed; otherwise every parquet file is used."""
    regions = {p.name.split("=", 1)[1]: p for p in Path(data_dir).iterdir()
               if p.is_dir() and p.name.startswith("region=")}
    if not regions:
        files = sorted(Path(data_dir).rglob("*.parquet"))
        print(f"  no region folders; using all {len(files):,} files")
        return files
    depth = max(len(r) for r in regions) - 1
    coarse = np.unique((np.asarray(source_ids, dtype=np.int64) >> 35) >> (2 * (12 - depth)))
    chosen, unresolved = set(), 0
    for c in map(int, coarse):
        name = BASE[c >> (2 * depth)] + "".join(str((c >> (2 * k)) & 3) for k in range(depth - 1, -1, -1))
        for n in range(len(name), 0, -1):
            if name[:n] in regions:
                chosen.add(name[:n])
                break
        else:
            unresolved += 1
    if unresolved:
        print(f"  warning: {unresolved} pixel(s) matched no region folder")
    files = sorted(f for r in chosen for f in regions[r].rglob("*.parquet"))
    gb = sum(f.stat().st_size for f in files) / 1e9
    print(f"  {len(chosen)} of {len(regions)} regions -> {len(files):,} files ({gb:.1f} GB)")
    return files


# ---------------- load your table ----------------
assert IN_TABLE.exists(), f"{IN_TABLE} not found; upload it next to this script"
suffix = IN_TABLE.suffix.lower()
if suffix == ".parquet":
    # read only the scalar columns: skips the old (clashing) spectra arrays in your file,
    # which we re-fetch cleanly from the Gaia archive below
    pf = pq.ParquetFile(IN_TABLE)
    keep = [f.name for f in pf.schema_arrow
            if not (pa.types.is_list(f.type) or pa.types.is_large_list(f.type)
                    or pa.types.is_fixed_size_list(f.type))]
    df_in = pq.read_table(IN_TABLE, columns=keep).to_pandas()
    assert SOURCE_ID_COL in df_in.columns, f"no {SOURCE_ID_COL} column; columns are {list(df_in.columns)}"
    if TEST_N:
        df_in = df_in.iloc[:TEST_N]
else:
    if suffix in (".csv", ".txt"):
        tin = Table.read(IN_TABLE, format="ascii.csv")
    else:
        tin = Table.read(IN_TABLE, memmap=True)
    assert SOURCE_ID_COL in tin.colnames, f"no {SOURCE_ID_COL} column; columns are {tin.colnames}"
    if TEST_N:
        tin = tin[:TEST_N]
    df_in = tin[[c for c in tin.colnames if tin[c].ndim == 1]].to_pandas()
for other in ("source_id_1", "source_id_2", "dr3_source_id"):     # ID sanity check
    if other in df_in.columns:
        print(f"  {SOURCE_ID_COL} == {other}: {(df_in[SOURCE_ID_COL] == df_in[other]).sum():,}/{len(df_in):,}")
df_in = df_in.dropna(subset=[SOURCE_ID_COL]).copy()
df_in["source_id"] = df_in[SOURCE_ID_COL].astype(np.int64)
if SOURCE_ID_COL != "source_id":
    df_in = df_in.drop(columns=[SOURCE_ID_COL])
df_in = df_in.drop_duplicates("source_id")
dr4_ids = np.unique(df_in["source_id"].to_numpy(np.int64))
print(f"{len(dr4_ids):,} unique source_ids from {IN_TABLE}")

# ---------------- fetch the continuous spectra ----------------
data_dir = Path(TABLE_DIR) if TABLE_DIR else find_table_dir(TABLE_NAME)
print(f"{TABLE_NAME}: {data_dir}")
first_file = next(data_dir.rglob("*.parquet"))
schema = pq.read_schema(first_file)
cols = list(schema.names)                    # ALL columns, correlations included
print(f"  columns ({len(cols)}): {', '.join(cols)}")
assert "source_id" in cols, "no source_id column in the XP table"
needed = [f"{b}_{c}" for b in ("bp", "rp") for c in
          ("coefficients", "coefficient_errors", "coefficient_correlations")]
missing = [c for c in needed if c not in cols]
if missing:
    print(f"  WARNING: expected GaiaXPy columns not found in the table: {missing}")

t0 = time.perf_counter()
files = region_files(data_dir, dr4_ids)
tab = fetch(files, dr4_ids, "source_id", cols)
assert tab is not None and tab.num_rows, "none of your source_ids were found in the XP table"
order = np.argsort(tab["source_id"].to_numpy(zero_copy_only=False))
tab = tab.take(pa.array(order))
print(f"  {tab.num_rows:,} rows in {time.perf_counter() - t0:.1f} s")

found = tab["source_id"].to_numpy(zero_copy_only=False).astype(np.int64)
not_found = np.setdiff1d(dr4_ids, found)
if len(not_found):
    csv = OUT_SPECTRA.with_name(f"{OUT_SPECTRA.stem}_not_found.csv")
    pd.DataFrame({"source_id": not_found}).to_csv(csv, index=False)
    print(f"  {len(not_found):,} source_ids have no continuous XP spectrum, listed in {csv}")

pq.write_table(tab, OUT_SPECTRA, compression="zstd")
print(f"wrote {tab.num_rows:,} spectra to {OUT_SPECTRA.resolve()}")

# ---------------- GaiaXPy synthetic photometry ----------------
if RUN_GAIAXPY:
    try:
        from gaiaxpy import PhotometricSystem, generate
    except ImportError:
        raise SystemExit("GaiaXPy is not installed here. Run `pip install --user GaiaXPy` "
                         "and re-run, or set RUN_GAIAXPY = False and use the spectra parquet.")

    available = PhotometricSystem.get_available_systems()["dr4"]
    upper = {a.upper(): a for a in available}
    systems = []
    for name in SYSTEMS:
        if name.upper() in upper:
            systems.append(PhotometricSystem[upper[name.upper()]])
        else:
            print(f"skipping unknown DR4 system '{name}'. Available: {list(available)}")
    assert systems, "no valid photometric systems selected"

    print("\nrunning GaiaXPy generate ...")
    phot = generate(str(OUT_SPECTRA), photometric_system=systems,
                    release=RELEASE, save_file=False)
    print(f"  photometry for {len(phot):,} sources, {len(phot.columns)} columns")

    overlap = [c for c in phot.columns if c in df_in.columns and c != "source_id"]
    merged = df_in.drop(columns=overlap).merge(phot, on="source_id", how="left")
    merged.to_parquet(OUT_PHOT, index=False)
    phot.to_csv(OUT_PHOT.with_suffix(".csv"), index=False)
    meta = phot.attrs.get("gaiaxpy_metadata")
    if meta is not None:
        (OUT_PHOT.with_name(f"{OUT_PHOT.stem}_metadata.txt")).write_text(str(meta))
    print(f"wrote {len(merged):,} rows x {len(merged.columns)} columns to {OUT_PHOT.resolve()}")
