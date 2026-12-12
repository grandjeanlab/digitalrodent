"""Split datasets that mix anesthesia states into sub-groups, for reporting.

Some datasets were acquired under more than one anesthesia state
(Awake_Rest: awake / iso / mediso; Douglas: iso / med / mediso;
Multicenter: awake / hal / iso / med / mediso). For calibration tables,
QQ plots and figures it is clearer to treat each state as its own group:

    Awake_Rest  ->  Awake_Rest_awake, Awake_Rest_iso, Awake_Rest_mediso

Datasets with a single anesthesia state keep their name.

This is only a label for grouping results. The normative model has no
dataset term, so it does not change the fit. Dataset_name itself is not
changed, because it is used to match mice (dataset + mouse ID).

Usage:
    from dataset_groups import add_dataset_group
    df = add_dataset_group(df)          # adds columns "Anesthesia_state" and "Dataset_group"
"""

import pandas as pd

ANESTHESIA_COLUMNS = {
    "Anesthesia_Iso": "iso",
    "Anesthesia_Med": "med",
    "Anesthesia_Mediso": "mediso",
    "Anesthesia_Hal": "hal",
}


def anesthesia_state(df: pd.DataFrame) -> pd.Series:
    """'awake', 'iso', 'med', 'mediso' or 'hal' for every scan.

    Works on the encoded model data (Anesthesia_Iso, Anesthesia_Med, ... columns,
    Model_dataframe.csv) and on the raw merged data (text column "Anesthesia",
    Combined_dataset.csv).
    """
    if any(col in df.columns for col in ANESTHESIA_COLUMNS):
        state = pd.Series("awake", index=df.index)
        for col, name in ANESTHESIA_COLUMNS.items():
            if col in df.columns:
                state[df[col] == 1] = name
        return state
    if "Anesthesia" in df.columns:
        return df["Anesthesia"].astype(str).str.strip().str.lower()
    raise KeyError("no anesthesia information: need Anesthesia_* columns or an 'Anesthesia' column")


def add_dataset_group(df: pd.DataFrame, dataset_col: str = "Dataset_name") -> pd.DataFrame:
    """Return a copy of df with 'Anesthesia_state' and 'Dataset_group' columns.

    Dataset_group = dataset name, plus _<anesthesia state> only for datasets
    that contain more than one anesthesia state.
    """
    out = df.copy()
    out["Anesthesia_state"] = anesthesia_state(out)
    n_states = out.groupby(dataset_col)["Anesthesia_state"].transform("nunique")
    out["Dataset_group"] = out[dataset_col].where(
        n_states == 1, out[dataset_col] + "_" + out["Anesthesia_state"]
    )
    return out


def dataset_group_table(df: pd.DataFrame, dataset_col: str = "Dataset_name") -> pd.DataFrame:
    """Scans and mice per dataset group (mice counted as dataset + Participant_Id)."""
    g = add_dataset_group(df, dataset_col)
    g["Mouse"] = g[dataset_col] + "|" + g["Participant_Id"].astype(str)
    return (g.groupby([dataset_col, "Dataset_group", "Anesthesia_state"])
             .agg(Scans=("Scan_id", "size"), Mice=("Mouse", "nunique"))
             .reset_index()
             .sort_values([dataset_col, "Scans"], ascending=[True, False]))
