#!/usr/bin/env python3
"""
kobo_data_dictionary.py
-----------------------
This builds a tidy data dictionary from my XLSForm and (optionally) maps each
'variable name' to the actual column name in my raw export (useful when KoBo
adds group prefixes). I also stash the raw survey/choices sheets in the same
workbook for traceability.
"""

import argparse
from pathlib import Path
import pandas as pd

def read_xlsform(form_path: Path):
    xls = pd.ExcelFile(form_path)
    survey = pd.read_excel(xls, sheet_name="survey")
    choices = pd.read_excel(xls, sheet_name="choices")
    # normalize headers
    survey.columns  = [str(c).strip().lower() for c in survey.columns]
    choices.columns = [str(c).strip().lower() for c in choices.columns]

    # label columns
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

    # parse types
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

    # list choices
    list_choices = {}
    if "list_name" in choices.columns and "name" in choices.columns:
        for ln, sub in choices.groupby("list_name"):
            sub = sub.fillna("")
            list_choices[ln] = [{"name": str(r["name"]), "label": str(r["label"])} for _, r in sub.iterrows()]

    # keep real questions
    qmeta = survey.fillna("")
    qmeta = qmeta[(qmeta["name"].astype(str).str.strip() != "") & (~qmeta["name"].astype(str).str.startswith("_"))]

    return survey, choices, qmeta[["name","label","qtype","list_name"]].copy(), list_choices

def find_raw_column(raw_cols, varname):
    # map survey name → raw column (handles group prefixes)
    if varname in raw_cols:
        return varname
    tail = [c for c in raw_cols if c.split("/")[-1] == varname]
    if tail:
        return sorted(tail, key=len)[0]
    ends = [c for c in raw_cols if c.endswith(varname)]
    if ends:
        return sorted(ends, key=len)[0]
    return ""

def main(form, raw, raw_sheet, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    survey, choices, qmeta, list_choices = read_xlsform(form)

    raw_cols = []
    if raw is not None:
        raw_df = pd.read_excel(raw, sheet_name=raw_sheet) if raw_sheet else pd.read_excel(raw)
        raw_cols = list(raw_df.columns)
        print(f"[info] raw sheet loaded for mapping: '{raw_sheet if raw_sheet else 'DEFAULT'}' with {len(raw_df)} rows")

    rows = []
    for _, r in qmeta.iterrows():
        nm = str(r["name"])
        ln = r["list_name"]
        chs = list_choices.get(ln, [])
        rows.append({
            "name": nm,
            "raw_column": find_raw_column(raw_cols, nm) if raw_cols else "",
            "label": str(r["label"]),
            "type": str(r["qtype"]),
            "list_name": ln,
            "choices": ", ".join([f"{c['name']}={c['label']}" for c in chs]) if chs else ""
        })
    dd = pd.DataFrame(rows)

    out_path = outdir / "data_dictionary.xlsx"
    with pd.ExcelWriter(out_path, engine="xlsxwriter") as xw:
        dd.to_excel(xw, index=False, sheet_name="data_dictionary")
        survey.to_excel(xw, index=False, sheet_name="survey_raw")
        choices.to_excel(xw, index=False, sheet_name="choices_raw")

    print(f"[done] saved: {out_path}")
    print("[note] If 'raw_column' is blank for some variables, either they are groups/notes or not present in the raw export.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", required=True, help="Path to XLSForm (e.g., Survey_Form_Kobo.xlsx)")
    ap.add_argument("--raw", required=False, default=None, help="Optional path to raw export (xlsx)")
    ap.add_argument("--raw-sheet", required=False, default=None, help="Name of the sheet with submissions (e.g., 'Emergency Preparedness Study')")
    ap.add_argument("--outdir", required=True, help="Where I want the outputs to go")
    args = ap.parse_args()
    main(Path(args.form), Path(args.raw) if args.raw else None, args.raw_sheet, Path(args.outdir))
