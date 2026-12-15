#!/usr/bin/env python
"""
Generate Gaia DR4 synthetic photometry from XP mean (continuous) spectra
using GaiaXPy, for the DESI/Kilic crossmatched parquet file.

The crossmatch contains both the XP *summary* table and the XP *continuous*
table. Where column names collided, the continuous-table ones were prefixed
with 'xpspec_'. This script rebuilds a clean input with the standard Gaia
column names before calling GaiaXPy.

Usage:
    python make_synthetic_photometry.py
    python make_synthetic_photometry.py --systems DR4_JKC DR4_SDSS
    python make_synthetic_photometry.py --from-archive   # fetch spectra by source_id
"""
import argparse
from pathlib import Path

import pandas as pd
from gaiaxpy import PhotometricSystem, generate

DEFAULT_INPUT = "../data/DESI_Kilic_DZs_GaiaDR4_XP.parquet"
DEFAULT_SYSTEMS = ["DR4_JKC", "DR4_SDSS", "DR4_PanSTARRS1", "DR4_Pristine_Ca_HK", "DR4_Pristine_Ca_HK_Std"]
RELEASE = "dr4"

# Columns that exist in both XP tables; continuous-table versions carry 'xpspec_'
COLLIDING = ["n_measurements", "n_rejected_measurements", "standard_deviation",
             "chi_squared", "n_relevant_bases", "relative_shrinking"]
# Continuous-table columns that did not collide (unprefixed in your file)
PLAIN = ["basis_function_id", "degrees_of_freedom", "n_parameters",
         "coefficients", "coefficient_errors", "coefficient_correlations"]


def build_clean_input(df):
    """Return a DataFrame with standard Gaia XP-continuous column names."""
    out = pd.DataFrame({"source_id": df["source_id"].astype("int64")})
    if "xpspec_solution_id" in df.columns:
        out["solution_id"] = df["xpspec_solution_id"]
    if "xpspec_spec_proc_flag" in df.columns:
        out["spec_proc_flag"] = df["xpspec_spec_proc_flag"]
    for band in ("bp", "rp"):
        for c in PLAIN:
            col = f"{band}_{c}"
            if col in df.columns:
                out[col] = df[col]
        for c in COLLIDING:
            src = f"xpspec_{band}_{c}"
            if src in df.columns:
                out[f"{band}_{c}"] = df[src]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    parser.add_argument("--list-systems", action="store_true")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--from-archive", action="store_true",
                        help="Ignore spectra in the file; download them from the "
                             "Gaia archive using source_id")
    args = parser.parse_args()

    available = PhotometricSystem.get_available_systems()["dr4"]
    if args.list_systems:
        print("Available DR4 systems:")
        for name in available:
            print("  ", name)
        return

    df = pd.read_parquet(args.input)
    print(f"Read {len(df)} rows, {len(df.columns)} columns")

    # --- Sanity checks on IDs ----------------------------------------------
    print("source_id unique:", df["source_id"].nunique(), "of", len(df))
    for other in ("source_id_1", "source_id_2", "dr3_source_id"):
        if other in df.columns:
            same = (df[other] == df["source_id"]).sum()
            print(f"  source_id == {other}: {same}/{len(df)}")

    # --- Choose systems -------------------------------------------------------
    upper = {a.upper(): a for a in available}
    systems = []
    for name in args.systems:
        if name.upper() in upper:
            systems.append(PhotometricSystem[upper[name.upper()]])
        else:
            print(f"Skipping unknown DR4 system '{name}'")
    if not systems:
        raise SystemExit("No valid systems selected. Use --list-systems.")

    # --- Prepare spectra input ----------------------------------------------
    clean = build_clean_input(df)
    has_corr = all(f"{b}_coefficient_correlations" in clean.columns for b in ("bp", "rp"))

    if args.from_archive or not has_corr:
        if not has_corr:
            print("\nNOTE: bp/rp_coefficient_correlations are not in the file, so flux "
                  "errors cannot be propagated from the local spectra.\n"
                  "Falling back to downloading the XP spectra from the Gaia archive "
                  "by source_id.\n")
        spectra_input = [int(s) for s in df["source_id"].unique()]
    else:
        spectra_input = clean

    # --- Generate ------------------------------------------------------------
    phot = generate(spectra_input, photometric_system=systems,
                    release=RELEASE, save_file=False)
    print(f"Generated photometry for {len(phot)} sources")
    print(phot.columns.tolist())

    # --- Save ----------------------------------------------------------------
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    phot.to_parquet(outdir / "synthetic_photometry.parquet", index=False)
    phot.to_csv(outdir / "synthetic_photometry.csv", index=False)

    overlap = [c for c in phot.columns if c in df.columns and c != "source_id"]
    merged = df.drop(columns=overlap).merge(phot, on="source_id", how="left")
    merged.to_parquet(outdir / "DESI_Kilic_DZs_with_synthphot.parquet", index=False)

    meta = phot.attrs.get("gaiaxpy_metadata")
    if meta is not None:
        pd.Series({"gaiaxpy_metadata": str(meta)}).to_json(outdir / "gaiaxpy_metadata.json")
    print(f"Saved results to {outdir}/")


if __name__ == "__main__":
    main()
