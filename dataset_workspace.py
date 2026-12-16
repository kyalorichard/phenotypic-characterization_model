"""Safe upload, schema normalization and validation for user-supplied livestock datasets."""
from __future__ import annotations
import pandas as pd

ALIASES = {
    "species": "Species", "animal_species": "Species", "species_name": "Species",
    "heart_girth": "Heart_Girth_cm", "heart_girth_cm": "Heart_Girth_cm", "hg_cm": "Heart_Girth_cm",
    "rump_height": "Height_Rump_cm", "height_rump": "Height_Rump_cm", "height_rump_cm": "Height_Rump_cm",
    "withers_height": "Height_Withers_cm", "height_withers": "Height_Withers_cm", "height_withers_cm": "Height_Withers_cm",
    "body_weight": "Body_Weight_kg", "body_weight_kg": "Body_Weight_kg", "weight_kg": "Body_Weight_kg",
    "breed": "Breed_Population", "breed_population": "Breed_Population", "population": "Breed_Population",
    "sex": "Animal_Sex", "animal_sex": "Animal_Sex", "district": "District", "region": "Region",
    "animal_id": "Animal_ID", "farmer_id": "Farmer_ID", "age": "Estimated_Age_Years",
    "estimated_age_years": "Estimated_Age_Years", "latitude": "GPS_Latitude", "longitude": "GPS_Longitude",
    "gps_latitude": "GPS_Latitude", "gps_longitude": "GPS_Longitude",
}
NUMERIC_RANGES = {
    "Heart_Girth_cm": (25, 150), "Height_Rump_cm": (25, 120),
    "Height_Withers_cm": (25, 120), "Body_Weight_kg": (5, 100),
    "Estimated_Age_Years": (0, 30), "GPS_Latitude": (-90, 90), "GPS_Longitude": (-180, 180),
}

def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    names = []
    for col in out.columns:
        key = "_".join(str(col).strip().lower().replace("-", " ").split())
        names.append(ALIASES.get(key, str(col).strip()))
    out.columns = names
    # Avoid silently choosing between duplicate aliases.
    if out.columns.duplicated().any():
        duplicates = out.columns[out.columns.duplicated()].tolist()
        raise ValueError("Multiple source columns map to the same field: " + ", ".join(sorted(set(duplicates))))
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return out

def validate_dataset(frame: pd.DataFrame):
    d = normalize_columns(frame)
    errors, warnings = [], []
    if len(d) == 0: errors.append("The uploaded file contains no data rows.")
    if "Species" not in d: errors.append("Required column missing: Species (values must identify goat or sheep).")
    else:
        d["Species"] = d["Species"].astype("string").str.strip().str.lower().map({
            "goat":"Goat", "goats":"Goat", "sheep":"Sheep", "ovine":"Sheep", "caprine":"Goat"
        })
        invalid = int(d["Species"].isna().sum())
        if invalid: errors.append(f"{invalid} row(s) have missing or unsupported Species values. Use Goat or Sheep.")
    numeric = [c for c in NUMERIC_RANGES if c in d]
    for col in numeric:
        original = d[col].copy()
        d[col] = pd.to_numeric(d[col], errors="coerce")
        bad_parse = int((original.notna() & d[col].isna()).sum())
        if bad_parse: warnings.append(f"{col}: {bad_parse} non-numeric value(s) were converted to missing.")
        lo, hi = NUMERIC_RANGES[col]
        out = d[col].notna() & ~d[col].between(lo, hi)
        if out.any():
            warnings.append(f"{col}: {int(out.sum())} value(s) outside the screening range {lo}–{hi}; retained and flagged.")
    if "Heart_Girth_cm" not in d:
        warnings.append("Heart_Girth_cm is absent: the dataset can be explored, but body-weight API compatibility is unavailable.")
    elif d["Heart_Girth_cm"].notna().sum() == 0:
        warnings.append("Heart_Girth_cm has no usable numeric values; body-weight estimation cannot be run.")
    if "Body_Weight_kg" not in d or d.get("Body_Weight_kg", pd.Series(dtype=float)).notna().sum() == 0:
        warnings.append("No observed Body_Weight_kg values: descriptive analysis is possible, but supervised model evaluation/training is not.")
    if d.duplicated().any(): warnings.append(f"{int(d.duplicated().sum())} fully duplicated row(s) detected.")
    for idcol in ("Animal_ID", "Record_ID"):
        if idcol in d and d[idcol].duplicated().any():
            warnings.append(f"{idcol} contains {int(d[idcol].duplicated().sum())} duplicate value(s); confirm whether repeated measurements are intentional.")
    return d, errors, warnings
