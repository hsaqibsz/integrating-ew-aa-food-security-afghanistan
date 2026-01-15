#!/usr/bin/env python3
"""
kobo_clean_wide.py
------------------
I wrote this to turn my KoBo/ODK raw export into a simple, analysis‑ready
"clean_wide.xlsx". One row per submission. I also expand select_multiple
questions into 0/1 columns. For select_one, I keep the original codes and add
a "<var>__label" column so I can read the data without cross‑checking choices.

Important: my raw export can have multiple sheets. I tell the script which one
to use via --raw-sheet (e.g., "Emergency Preparedness Study").
"""

import argparse
from pathlib import Path
import pandas as pd

def read_xlsform(form_path: Path):
    # I read 'survey' and 'choices' from the XLSForm (form spec), not from the raw data.
    xls = pd.ExcelFile(form_path)
    survey = pd.read_excel(xls, sheet_name="survey")
    choices = pd.read_excel(xls, sheet_name="choices")

    # normalize headers
    survey.columns  = [str(c).strip().lower() for c in survey.columns]
    choices.columns = [str(c).strip().lower() for c in choices.columns]

    # find a label column (label or label::<lang>)
    def find_label_col(df):
        for c in df.columns:
            cc = str(c).strip().lower()
            if cc == "label" or cc.startswith("label::"):
                return c
        return None

    s_lab = find_label_col(survey)
    c_lab = find_label_col(choices)
    survey["label"]  = survey[s_lab]  if s_lab else ""
    choices["label"] = choices[c_lab] if c_lab else ""

    # parse "select_one list" / "select_multiple list"
    def parse_type(t):
        t = str(t).strip()
        if t.startswith("select_one"):
            parts = t.split()
            return ("select_one", parts[1] if len(parts) > 1 else None)
        if t.startswith("select_multiple"):
            parts = t.split()
            return ("select_multiple", parts[1] if len(parts) > 1 else None)
        return (t, None)

    survey["qtype"], survey["list_name"] = zip(*survey["type"].astype(str).map(parse_type))

    # build choices dict (what codes exist for each list)
    list_choices = {}
    if "list_name" in choices.columns and "name" in choices.columns:
        for ln, sub in choices.groupby("list_name"):
            sub = sub.fillna("")
            list_choices[ln] = [{"name": str(r["name"]), "label": str(r["label"])} for _, r in sub.iterrows()]

    # keep only named questions (skip groups)
    qmeta = survey.fillna("")
    qmeta = qmeta[(qmeta["name"].astype(str).str.strip() != "") & (~qmeta["name"].astype(str).str.startswith("_"))]

    return survey, choices, qmeta[["name","label","qtype","list_name"]].copy(), list_choices

def find_raw_column(raw_cols, varname):
    # map 'name' to raw column (handles group prefixes like 'grp/var')
    if varname in raw_cols:
        return varname
    tail = [c for c in raw_cols if c.split("/")[-1] == varname]
    if tail:
        return sorted(tail, key=len)[0]
    ends = [c for c in raw_cols if c.endswith(varname)]
    if ends:
        return sorted(ends, key=len)[0]
    return None

def expand_select_multiple(df, colname, varname, choice_list):
    series = df[colname].fillna("").astype(str)
    for ch in choice_list:
        code = str(ch["name"])
        out_col = f"{varname}__{code}"
        df[out_col] = series.apply(lambda s: 1 if code in s.split() else 0).astype("int8")
    return df

def label_select_one(df, colname, varname, choice_list):
    code2lab = {str(c["name"]): c["label"] for c in choice_list}
    df[f"{varname}__label"] = df[colname].map(code2lab)
    return df

def main(form, raw, raw_sheet, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    survey, choices, qmeta, list_choices = read_xlsform(form)

    # I read the exact sheet the user told me to (raw data lives there).
    raw_df = pd.read_excel(raw, sheet_name=raw_sheet) if raw_sheet else pd.read_excel(raw)
    print(f"[info] raw sheet loaded: '{raw_sheet if raw_sheet else 'DEFAULT'}' → {len(raw_df)} rows")

    clean = raw_df.copy()
    raw_cols = list(clean.columns)

    expanded_multis = 0
    labeled_singles = 0

    for _, q in qmeta.iterrows():
        nm = str(q["name"])
        qt = str(q["qtype"])
        ln = q["list_name"]
        ch = list_choices.get(ln, [])
        col = find_raw_column(raw_cols, nm)
        if col is None:
            continue
        if qt == "select_multiple" and ch:
            clean = expand_select_multiple(clean, col, nm, ch)
            expanded_multis += 1
        elif qt == "select_one" and ch:
            clean = label_select_one(clean, col, nm, ch)
            labeled_singles += 1

    out_path = outdir / "clean_wide.xlsx"
    with pd.ExcelWriter(out_path, engine="xlsxwriter") as xw:
        clean.to_excel(xw, index=False, sheet_name="responses_wide")

    print(f"[done] saved: {out_path}")
    print(f"[note] select_multiple expanded: {expanded_multis}")
    print(f"[note] select_one labeled: {labeled_singles}")
    print("[note] KoBo meta columns are kept as-is for traceability.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", required=True, help="Path to XLSForm (e.g., Survey_Form_Kobo.xlsx)")
    ap.add_argument("--raw", required=True, help="Path to KoBo raw export (xlsx)")
    ap.add_argument("--raw-sheet", required=False, default=None, help="Name of the sheet with the submissions (e.g., 'Emergency Preparedness Study')")
    ap.add_argument("--outdir", required=True, help="Where I want the outputs to go")
    args = ap.parse_args()
    main(Path(args.form), Path(args.raw), args.raw_sheet, Path(args.outdir))
