import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import acf

def clean_dates_data(dates_data):
    '''
    Clean the dates data

    Parameters
    ----------
    dates_data : pd.DataFrame
        Dataframe containing the epoch information with three columns: 
        'epoch number', 'date', 'day'

    Returns
    -------
    dates_data : pd.DataFrame
        Dataframe containing the cleaned epoch information
    '''

    # Extract day of the week
    dates_data['day_of_week'] = dates_data['date'].str.extract(r'(Mon|Tue|Wed|Thu|Fri|Sat|Sun)')
    
    # Extract time
    dates_data['time_chr'] = dates_data['date'].str.extract(r'(\d{1,2}:\d{2}:\d{2})')
    dates_data['time'] = pd.to_datetime(dates_data['time_chr'], format='%H:%M:%S')
    
    # Extract and clean date
    dates_data['date_chr'] = dates_data['date'].str.replace(r'\d{1,2}:\d{2}:\d{2} ', '', regex=True)
    dates_data['date'] = pd.to_datetime(dates_data['date_chr'])
    
    # Combine date and time
    dates_data['datetime'] = pd.to_datetime(dates_data['date_chr'] + ' ' + dates_data['time_chr'])

    return dates_data


def clean_redwood_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean redwood sensor dataframe.
    Goal: standardize columns/types + flag/convert obvious invalid values to NaN,
    without over-cleaning and deleting real canopy variability.
    """
    df = df.copy()

    # Column names in CSV sometimes have leading spaces (load.py already strips, but safe)
    df.columns = df.columns.str.strip()

    # Ensure numeric types where expected
    numeric_cols = ["epoch", "nodeid", "parent", "voltage", "depth",
                    "humidity", "humid_temp", "humid_adj", "hamatop", "hamabot"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- basic physical plausibility filters (turn impossible -> NaN) ----
    # humidity should be in [0, 100]
    if "humidity" in df.columns:
        df.loc[(df["humidity"] < 0) | (df["humidity"] > 100), "humidity"] = np.nan

    # temperature: very generous bounds to avoid deleting real extremes
    if "humid_temp" in df.columns:
        df.loc[(df["humid_temp"] < -30) | (df["humid_temp"] > 70), "humid_temp"] = np.nan

    # PAR channels: negative is not physical
    for par_col in ["hamatop", "hamabot"]:
        if par_col in df.columns:
            df.loc[df[par_col] < 0, par_col] = np.nan

    # Optional: add a helpful flag for later Q9 diagnostics (don’t filter, just flag)
    if "voltage" in df.columns:
        df["low_voltage_flag"] = df["voltage"] < 2.4

    # Helpful derived time (if result_time exists)
    if "result_time" in df.columns:
        # This often comes in as a string; keep it as datetime if parseable
        df["result_time"] = pd.to_datetime(df["result_time"], errors="coerce")

    return df


def clean_mote_location_data(mote: pd.DataFrame) -> pd.DataFrame:
    """
    Clean mote location dataframe: types + consistent labels.
    Expected columns from mote-location-data.txt:
    nodeid, height_m, direction, dist_m, tree_pos
    """
    mote = mote.copy()
    mote.columns = mote.columns.str.strip()

    # Enforce types
    if "nodeid" in mote.columns:
        mote["nodeid"] = pd.to_numeric(mote["nodeid"], errors="coerce").astype("Int64")
    if "height_m" in mote.columns:
        mote["height_m"] = pd.to_numeric(mote["height_m"], errors="coerce")
    if "dist_m" in mote.columns:
        mote["dist_m"] = pd.to_numeric(mote["dist_m"], errors="coerce")

    # Normalize tree position (edge/interior)
    if "tree_pos" in mote.columns:
        mote["tree_pos"] = mote["tree_pos"].astype(str).str.strip().str.lower()
        mote.loc[~mote["tree_pos"].isin(["edge", "interior"]), "tree_pos"] = np.nan

    # Normalize direction strings (keep as categorical-ish text)
    if "direction" in mote.columns:
        mote["direction"] = mote["direction"].astype(str).str.strip().str.upper().replace({"S  ":"S"})

    return mote