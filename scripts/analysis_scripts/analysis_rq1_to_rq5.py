#!/usr/bin/env python3
"""
Analysis & Visualization Pipeline for RQ1–RQ5
Early Warning & Anticipatory Action in Northern Afghanistan

Usage:
  python analysis_rq1_to_rq5.py --input /path/to/clean_wide.xlsx --outdir ./outputs --style grayscale

Notes:
- Uses matplotlib (no seaborn) with optional grayscale style (recommended).
- Robust to common data entry variants ("Yes"/"1"/"selected"/"x").
- If statsmodels or scikit-learn are unavailable, model sections are skipped gracefully.
"""

import argparse, os, math, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# Optional libs
try:
    import statsmodels.api as sm
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    STATS_OK = True
except Exception:
    STATS_OK = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

try:
    from scipy.stats import spearmanr, fisher_exact
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

# ------------------------- Helpers -------------------------

YES_SET = {"1","yes","y","true","t","selected","checked","x"}

def is_yes(v):
    """Coerce messy checkbox responses to binary 0/1."""
    if pd.isna(v): return False
    if isinstance(v,(int,float)):
        return (not np.isnan(v)) and (v != 0)
    s = str(v).strip().lower()
    return s in YES_SET

def binarize(df_sub: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df_sub.index)
    for c in df_sub.columns:
        out[c] = df_sub[c].map(lambda v: 1 if is_yes(v) else 0).astype(int)
    return out

def suffix_labels(cols):
    """Shorten 'Group/Item' style column names to the last piece for plots/tables."""
    return [c.split("/")[-1] if "/" in c else c for c in cols]

def tidy_counts(bin_df: pd.DataFrame, label="option") -> pd.DataFrame:
    """Return counts & shares for multi-select binaries."""
    if bin_df is None or bin_df.empty:
        return pd.DataFrame(columns=[label,"n","share"])
    counts = bin_df.sum().sort_values(ascending=False)
    n = len(bin_df)
    return pd.DataFrame({
        label: suffix_labels(counts.index),
        "n": counts.values,
        "share": (counts.values / n).round(3)
    })

def map_likert(series: pd.Series, mapping: dict) -> pd.Series:
    """Map Likert-like text to ordered numeric scores with best-effort matching."""
    out = []
    for x in series.astype(str):
        low = x.strip().lower()
        if low in mapping:
            out.append(mapping[low])
        elif "not applicable" in low or low == "nan" or low == "":
            out.append(np.nan)
        else:
            # best-effort contains match
            matched = [mapping[k] for k in mapping if k in low]
            out.append(matched[0] if matched else np.nan)
    return pd.Series(out, index=series.index).astype(float)

def find_col(df: pd.DataFrame, sub: str):
    """Find first column containing substring (case-insensitive)."""
    for c in df.columns:
        if sub.lower() in c.lower():
            return c
    return None

def jaccard_matrix(bin_df: pd.DataFrame) -> pd.DataFrame:
    if bin_df.empty or bin_df.shape[1] < 2:
        return pd.DataFrame()
    X = bin_df.values.astype(bool)
    m = X.shape[1]
    J = np.zeros((m,m), dtype=float)
    for i in range(m):
        Ai = X[:,i]
        for j in range(m):
            Aj = X[:,j]
            inter = np.logical_and(Ai, Aj).sum()
            uni   = np.logical_or(Ai, Aj).sum()
            J[i,j] = inter/uni if uni>0 else 0.0
    return pd.DataFrame(J, index=bin_df.columns, columns=bin_df.columns)

def plot_barh_counts(tbl: pd.DataFrame, title: str, xlabel: str, outpath: Path):
    """Horizontal bar chart for counts (no explicit colors, user can apply grayscale style)."""
    if tbl is None or tbl.empty: return
    tbl2 = tbl.sort_values("n", ascending=True)
    plt.figure()
    plt.barh(range(len(tbl2)), tbl2["n"].values)
    plt.yticks(range(len(tbl2)), tbl2.iloc[:,0].astype(str).values)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()

def plot_heatmap(mat_df: pd.DataFrame, title: str, outpath: Path):
    if mat_df is None or mat_df.empty: return
    plt.figure()
    im = plt.imshow(mat_df.values, aspect="auto")
    plt.xticks(range(len(mat_df.columns)), suffix_labels(mat_df.columns), rotation=45, ha="right")
    plt.yticks(range(len(mat_df.index)), suffix_labels(mat_df.index))
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ------------------------- Main -------------------------

def main(args):
    # Style (use grayscale if requested explicitly)
    if args.style and args.style.lower().startswith("gray"):
        plt.style.use("grayscale")

    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    tbldir = outdir / "tables"
    ensure_dir(figdir)
    ensure_dir(tbldir)

    # Load
    df = pd.read_excel(args.input)

    # Column finders
    org_type_col = find_col(df, "what type of organization")
    tools_cols   = [c for c in df.columns if "which tools or platforms are primarily used?/" in c.lower()]
    data_cols    = [c for c in df.columns if "main sources of data your organization relies on for early warning?/" in c.lower()]
    actions_cols = [c for c in df.columns if "which anticipatory actions have been implemented?/" in c.lower()]
    prov_cols    = [c for c in df.columns if "which northern provinces does your organization currently operate?/" in c.lower()]
    review_cols  = [c for c in df.columns if "mechanisms are in place to review the effectiveness of anticipatory actions?/" in c.lower()]
    acc_col      = find_col(df, "rate the accuracy of these systems")
    eff_col      = find_col(df, "rate the effectiveness of your anticipatory actions")

    # Build binaries & indices
    tools_bin   = binarize(df[tools_cols]) if tools_cols else pd.DataFrame(index=df.index)
    data_bin    = binarize(df[data_cols]) if data_cols else pd.DataFrame(index=df.index)
    actions_bin = binarize(df[actions_cols]) if actions_cols else pd.DataFrame(index=df.index)
    prov_bin    = binarize(df[prov_cols]) if prov_cols else pd.DataFrame(index=df.index)
    review_bin  = binarize(df[review_cols]) if review_cols else pd.DataFrame(index=df.index)

    df["Tools_Count"]       = tools_bin.sum(axis=1) if not tools_bin.empty else 0
    df["DataSources_Count"] = data_bin.sum(axis=1) if not data_bin.empty else 0
    df["Actions_Count"]     = actions_bin.sum(axis=1) if not actions_bin.empty else 0
    df["Provinces_Count"]   = prov_bin.sum(axis=1) if not prov_bin.empty else 0
    df["Review_Count"]      = review_bin.sum(axis=1) if not review_bin.empty else 0

    # ---------------- RQ1 ----------------
    tools_tbl   = tidy_counts(tools_bin, "Tool/Platform")
    data_tbl    = tidy_counts(data_bin,  "Data source")
    actions_tbl = tidy_counts(actions_bin,"Anticipatory action")
    prov_tbl    = tidy_counts(prov_bin,  "Province")

    plot_barh_counts(tools_tbl,   "EW tools/platforms used", "Number of organisations", figdir/"rq1_tools_counts.png")
    plot_barh_counts(data_tbl,    "Data sources used for EW", "Number of organisations", figdir/"rq1_data_sources_counts.png")
    plot_barh_counts(actions_tbl, "Anticipatory actions implemented", "Number of organisations", figdir/"rq1_actions_counts.png")
    plot_barh_counts(prov_tbl,    "Operational presence by province", "Number of organisations", figdir/"rq1_provinces_counts.png")

    tools_j = jaccard_matrix(tools_bin)
    if not tools_j.empty:
        plot_heatmap(tools_j, "Tool co-occurrence (Jaccard)", figdir/"rq1_tools_jaccard.png")

    # Save RQ1 tables
    with pd.ExcelWriter(tbldir/"rq1_tables.xlsx", engine="xlsxwriter") as xw:
        tools_tbl.to_excel(xw, sheet_name="Tools", index=False)
        data_tbl.to_excel(xw, sheet_name="DataSources", index=False)
        actions_tbl.to_excel(xw, sheet_name="Actions", index=False)
        prov_tbl.to_excel(xw, sheet_name="Provinces", index=False)

    # ---------------- RQ2 ----------------
    acc_map = {"not accurate":1,"occasionally accurate":2,"moderately accurate":3,"very accurate":4}
    eff_map = {"not effective":1,"minimally effective":2,"moderately effective":3,"highly effective":4}
    df["EW_Accuracy_4"]      = map_likert(df[acc_col], acc_map) if acc_col else np.nan
    df["AA_Effectiveness_4"] = map_likert(df[eff_col], eff_map) if eff_col else np.nan

    def plot_dist(series: pd.Series, labels: dict, title: str, outpng: Path):
        if series is None or series.dropna().empty: return
        s = series.dropna()
        counts = s.value_counts().sort_index()
        lbls = [labels[i] for i in counts.index.astype(int)]
        plt.figure()
        plt.bar(lbls, counts.values)
        plt.ylabel("Number of organisations")
        plt.title(title)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(outpng, dpi=220)
        plt.close()

    plot_dist(df["EW_Accuracy_4"], acc_map, "Perceived accuracy of EW forecasting", figdir/"rq2_accuracy_dist.png")
    plot_dist(df["AA_Effectiveness_4"], eff_map, "Effectiveness of anticipatory actions", figdir/"rq2_effectiveness_dist.png")

    # By review count medians
    by_rev = pd.DataFrame()
    if "Review_Count" in df and not pd.isna(df["Review_Count"]).all():
        by_rev = df[["EW_Accuracy_4","AA_Effectiveness_4","Review_Count"]].dropna().groupby("Review_Count").median().reset_index()
        if not by_rev.empty:
            plt.figure()
            plt.plot(by_rev["Review_Count"], by_rev["EW_Accuracy_4"], marker="o")
            plt.xlabel("Number of review mechanisms")
            plt.ylabel("Median EW accuracy (1–4)")
            plt.title("EW accuracy vs review mechanisms (median)")
            plt.tight_layout()
            plt.savefig(figdir/"rq2_accuracy_by_review.png", dpi=220); plt.close()

            plt.figure()
            plt.plot(by_rev["Review_Count"], by_rev["AA_Effectiveness_4"], marker="o")
            plt.xlabel("Number of review mechanisms")
            plt.ylabel("Median AA effectiveness (1–4)")
            plt.title("AA effectiveness vs review mechanisms (median)")
            plt.tight_layout()
            plt.savefig(figdir/"rq2_effectiveness_by_review.png", dpi=220); plt.close()

    # Ordered logit models (if available)
    if STATS_OK:
        def ordered_logit(ycol, Xcols, tag):
            yv = df[ycol].rename("y")
            X = df[Xcols].copy()
            dat = pd.concat([yv, X], axis=1).dropna()
            if dat["y"].nunique() < 3 or len(dat) < 25:
                return None
            mdl = OrderedModel(dat["y"], dat.drop(columns=["y"]), distr='logit')
            res = mdl.fit(method='bfgs', disp=False)
            # forest-like OR plot
            params = res.params
            bse = res.bse
            keep = [c for c in Xcols if c in params.index]
            if not keep: return res
            OR = np.exp(params[keep].values)
            lo = np.exp(params[keep].values - 1.96*bse[keep].values)
            hi = np.exp(params[keep].values + 1.96*bse[keep].values)
            y = np.arange(len(keep))
            plt.figure()
            plt.errorbar(OR, y, xerr=[OR-lo, hi-OR], fmt='o')
            plt.axvline(1.0, linestyle='--')
            plt.yticks(y, keep)
            plt.xlabel("Odds ratio (per unit increase)")
            plt.title(f"Predictors of higher {tag}")
            plt.tight_layout()
            safe_tag = tag.lower().replace(" ","_")
            plt.savefig(figdir/f"rq2_forest_{safe_tag}.png", dpi=220); plt.close()
            return res

        res_acc = ordered_logit("EW_Accuracy_4", ["Tools_Count","DataSources_Count","Review_Count","Provinces_Count"], "EW accuracy")
        res_eff = ordered_logit("AA_Effectiveness_4", ["Tools_Count","DataSources_Count","Review_Count","Provinces_Count","EW_Accuracy_4"], "AA effectiveness")

        # Save summaries (text) if available
        with open(tbldir/"rq2_models.txt","w") as f:
            if res_acc: f.write(str(res_acc.summary())+"\n\n")
            if res_eff: f.write(str(res_eff.summary())+"\n\n")

    # ---------------- RQ3 ----------------
    challenge_cols = [c for c in df.columns if "what are the main challenges your organization faces in integrating anticipatory actions with early warning systems?/" in c.lower()]
    ch_bin = binarize(df[challenge_cols]) if challenge_cols else pd.DataFrame(index=df.index)
    bar_tbl = tidy_counts(ch_bin, "Barrier")
    plot_barh_counts(bar_tbl, "Top barriers to integrating AA with EW", "Number of organisations", figdir/"rq3_barriers_counts.png")

    # Co-occurrence heatmap
    ch_j = jaccard_matrix(ch_bin)
    if not ch_j.empty:
        plot_heatmap(ch_j, "Barrier co-occurrence (Jaccard)", figdir/"rq3_barriers_jaccard.png")

    # Org-type breakdown
    if org_type_col and not ch_bin.empty:
        top_cols = ch_bin.sum().sort_values(ascending=False).index[:6]
        sub = pd.concat([df[[org_type_col]], ch_bin[top_cols]], axis=1)
        org_prop = sub.groupby(org_type_col).mean().round(3)
        org_prop.to_excel(tbldir/"rq3_barriers_by_orgtype.xlsx")

    # Save RQ3 tables
    with pd.ExcelWriter(tbldir/"rq3_tables.xlsx", engine="xlsxwriter") as xw:
        bar_tbl.to_excel(xw, sheet_name="BarrierCounts", index=False)
        if not ch_j.empty:
            ch_j.to_excel(xw, sheet_name="BarrierJaccard")

    # ---------------- RQ4 ----------------
    df["Success_strict"] = ((df["EW_Accuracy_4"]>=4) & (df["AA_Effectiveness_4"]>=4)).astype(int)
    df["Success_any"]    = ((df["EW_Accuracy_4"]>=4) | (df["AA_Effectiveness_4"]>=4)).astype(int)

    # Candidate practices
    def pick(col_list, keyword):
        for c in col_list:
            if keyword.lower() in c.lower():
                return c
        return None

    features = {}
    # Data sources
    for key,kw in [
        ("Primary data as input", "Primary data collection"),
        ("Community feedback as input", "Community feedback"),
        ("Satellite imagery as input", "Satellite imagery"),
    ]:
        col = pick(data_cols, kw)
        if col: features[key] = df[col].map(is_yes).astype(int)
    # Tools
    for key,kw in [
        ("RS/GIS tools", "Remote Sensing/GIS"),
        ("WFP mVAM / REACH", "WFP mVAM"),
        ("Community-based monitoring (tool)", "Community-based monitoring"),
    ]:
        col = pick(tools_cols, kw)
        if col: features[key] = df[col].map(is_yes).astype(int)
    # Reviews
    features["Review count ≥3"] = (df["Review_Count"]>=3).astype(int)
    features["Review count =2 or 3"] = ((df["Review_Count"]==2)|(df["Review_Count"]==3)).astype(int)

    rows = []
    y = df["Success_any"]
    for name, s in features.items():
        a = pd.DataFrame({"x": s, "y": y}).dropna()
        if a["x"].nunique()<2:
            continue
        c11 = int(((a["x"]==1) & (a["y"]==1)).sum())
        c10 = int(((a["x"]==1) & (a["y"]==0)).sum())
        c01 = int(((a["x"]==0) & (a["y"]==1)).sum())
        c00 = int(((a["x"]==0) & (a["y"]==0)).sum())
        if SCIPY_OK:
            try:
                odds, p = fisher_exact([[c11,c10],[c01,c00]], alternative="two-sided")
            except Exception:
                p = np.nan
        else:
            p = np.nan
        rate1 = c11 / (c11 + c10) if (c11 + c10) > 0 else np.nan
        rate0 = c01 / (c01 + c00) if (c01 + c00) > 0 else np.nan
        rows.append({"feature":name, "success_rate_with":round(rate1,3), "success_rate_without":round(rate0,3), "rate_diff":round((rate1-rate0),3), "fisher_p": (np.round(p,3) if not (isinstance(p,float) and np.isnan(p)) else "")})
    biv = pd.DataFrame(rows).sort_values("rate_diff", ascending=False)

    # Plot top practices by rate difference
    top = biv.head(10).copy()
    if not top.empty:
        plt.figure()
        plt.barh(range(len(top)), top["rate_diff"].values)
        plt.yticks(range(len(top)), top["feature"].values)
        plt.xlabel("Success rate difference (with - without)")
        plt.title("Practices associated with higher success (any high)")
        plt.tight_layout()
        plt.savefig(figdir/"rq4_practices_success.png", dpi=220); plt.close()

    # Optional LASSO & small decision tree for interpretability
    if SKLEARN_OK and not features == {}:
        X = pd.DataFrame(features).fillna(0).astype(int)
        y = df["Success_any"].fillna(0).astype(int)
        keep = ~y.isna()
        y = y[keep]; X = X.loc[keep]
        if y.sum() >= 5 and X.shape[0] >= 25:
            pipe = Pipeline([("scaler", StandardScaler(with_mean=False)),
                             ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=1200))])
            pipe.fit(X,y)
            clf = pipe.named_steps["clf"]
            coefs = pd.Series(clf.coef_[0], index=X.columns).sort_values(key=np.abs, ascending=False)
            coefs.to_csv(tbldir/"rq4_lasso_coeffs.csv")

            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
            tree.fit(X,y)
            with open(tbldir/"rq4_tree_rules.txt","w") as f:
                f.write(export_text(tree, feature_names=list(X.columns)))

    # Save RQ4 tables
    with pd.ExcelWriter(tbldir/"rq4_tables.xlsx", engine="xlsxwriter") as xw:
        biv.to_excel(xw, sheet_name="Bivariate_Practices", index=False)

    # ---------------- RQ5 ----------------
    # Build a simple recommendations matrix driven by signal strengths & barrier prevalence
    # Fallback numbers if barrier shares not present
    bar_share = (bar_tbl.set_index("Barrier")["share"] if not bar_tbl.empty else pd.Series(dtype=float))
    def share_for(k, default):
        if bar_share.empty: return default
        hits = [i for i in bar_share.index if k.lower() in i.lower()]
        return float(bar_share[hits[0]]) if hits else default

    share_flex = share_for("flexible financing", 0.83)
    share_tech = share_for("technical", 0.51)
    share_sop  = share_for("protocol", 0.25)
    share_coord= share_for("coordination", 0.21)

    def score_imp(base, txt):
        boost=0.0
        t = txt.lower()
        if "financ" in t: boost += (0.8 if share_flex>=0.5 else 0.4)
        if "technical" in t: boost += (0.6 if share_tech>=0.5 else 0.3)
        if "protocol" in t or "sop" in t: boost += (0.4 if share_sop>=0.2 else 0.2)
        if "coordination" in t: boost += (0.4 if share_coord>=0.2 else 0.2)
        val = min(1.0, 0.5*base + 0.5*boost)
        return round(val*5,1)

    def score_fez(base, cost, deps):
        f = base
        if cost=="$$": f -= 0.1
        if cost=="$$$": f -= 0.25
        if any(k in deps.lower() for k in ["donor","legal","procurement","storage","fiduciary"]):
            f -= 0.1
        return round(max(0, min(5, f*5)), 1)

    recs = [
        {"Recommendation":"Institutionalise 2–3 review mechanisms (AAR, PDM, RTE/community feedback) in AA SOPs",
         "Barrier":"Learning gaps; delayed course-correction",
         "Owner":"All implementing agencies","Level":"Org/District","Lead time":"0–3m","Cost":"$","Dependencies":"Templates; staff; scheduling",
         "impact_basis":0.65,"feas_basis":0.9},
        {"Recommendation":"Pre-agreed district-level trigger SOPs (IPC + market + RS/community)",
         "Barrier":"Protocol gaps; coordination delays",
         "Owner":"Lead agency + Cluster; Authorities/Donors","Level":"District/Provincial","Lead time":"3–6m","Cost":"$","Dependencies":"Risk analysis; sign-off; endorsement",
         "impact_basis":0.7,"feas_basis":0.8},
        {"Recommendation":"Streamline EW stack to ≤2 core tools + one validation source",
         "Barrier":"Operational complexity; activation delays",
         "Owner":"All agencies","Level":"Org","Lead time":"0–3m","Cost":"$","Dependencies":"Internal agreement; dashboard update",
         "impact_basis":0.6,"feas_basis":0.9},
        {"Recommendation":"Embed lightweight primary data checks to validate EW signals",
         "Barrier":"Data quality/trust in triggers",
         "Owner":"Implementers; TPMs","Level":"District","Lead time":"0–3m","Cost":"$","Dependencies":"Questionnaire; sampling; hotline",
         "impact_basis":0.55,"feas_basis":0.8},
        {"Recommendation":"Technical upskilling + drills (thresholds/trigger logic, tabletop/dry-run)",
         "Barrier":"Lack of technical expertise",
         "Owner":"Lead agencies; Training partners","Level":"Org/District","Lead time":"0–3m","Cost":"$","Dependencies":"Curriculum; facilitators",
         "impact_basis":0.55,"feas_basis":0.85},
        {"Recommendation":"Coordination micro-protocols (who alerts/approves/acts) with named alternates",
         "Barrier":"Weak coordination; decision bottlenecks",
         "Owner":"Cluster lead; Agencies; Authorities","Level":"Provincial/District","Lead time":"0–3m","Cost":"$","Dependencies":"TORs; contacts; drills",
         "impact_basis":0.5,"feas_basis":0.85},
        {"Recommendation":"Flexible financing window (pre-arranged AA contingency)",
         "Barrier":"Rigid/absent flexible financing",
         "Owner":"Donors; UN/Cluster; Authorities","Level":"National/Provincial","Lead time":"6–12m","Cost":"$$$","Dependencies":"Donor policy; fiduciary controls",
         "impact_basis":0.9,"feas_basis":0.52},
        {"Recommendation":"Vendor/FSP agreements & liquidity mapping for cash readiness",
         "Barrier":"Market/delivery constraints for cash",
         "Owner":"Implementers; FSPs","Level":"District","Lead time":"3–6m","Cost":"$$","Dependencies":"FSP partners; due diligence",
         "impact_basis":0.5,"feas_basis":0.65},
        {"Recommendation":"District dashboards (IPC + price + RS anomaly + community signal) — weekly",
         "Barrier":"Signal clarity; timeliness",
         "Owner":"Info Mgmt units; Cluster IM","Level":"District/Provincial","Lead time":"3–6m","Cost":"$$","Dependencies":"Data pipelines; IM capacity",
         "impact_basis":0.5,"feas_basis":0.6},
        {"Recommendation":"Data-sharing MOUs with service-level timelines",
         "Barrier":"Data timeliness; siloing",
         "Owner":"Agencies; Cluster; Authorities","Level":"Provincial/National","Lead time":"3–6m","Cost":"$","Dependencies":"Legal review; templates",
         "impact_basis":0.45,"feas_basis":0.75},
        {"Recommendation":"Preposition priority in-kind/agri inputs pre–lean season",
         "Barrier":"Logistics/supply lags",
         "Owner":"Implementers; Logistics cluster","Level":"District/Provincial","Lead time":"3–6m","Cost":"$$$","Dependencies":"Storage; procurement",
         "impact_basis":0.5,"feas_basis":0.55},
    ]

    mat = pd.DataFrame(recs)
    mat["Impact"] = [score_imp(r["impact_basis"], r["Barrier"]) for _, r in mat.iterrows()]
    mat["Feasibility"] = [score_fez(r["feas_basis"], r["Cost"], r["Dependencies"]) for _, r in mat.iterrows()]
    mat["Priority"] = (mat["Impact"] * mat["Feasibility"]).round(1)
    def pclass(v):
        if v >= 16: return "A (Do now)"
        if v >= 9:  return "B (Plan/phase)"
        return "C (Opportunistic)"
    mat["Priority class"] = mat["Priority"].apply(pclass)
    mat = mat.sort_values(["Priority","Impact"], ascending=False)

    mat.to_excel(tbldir/"rq5_recommendations_matrix.xlsx", index=False)

    # Save a run log
    with open(outdir/"RUNLOG.txt","w") as f:
        f.write("Analysis completed.\n")
        f.write(f"Input: {args.input}\n")
        f.write(f"Outputs:\n - Figures: {figdir}\n - Tables: {tbldir}\n")
        f.write("Optional models: statsmodels={} sklearn={}\n".format(STATS_OK, SKLEARN_OK))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RQ1–RQ5 analysis & visualization pipeline")
    parser.add_argument("--input", required=True, help="Path to clean_wide.xlsx")
    parser.add_argument("--outdir", default="./outputs", help="Output directory")
    parser.add_argument("--style", default="grayscale", help="Matplotlib style (e.g., 'grayscale' or 'default')")
    args = parser.parse_args()

    # Dependencies
    import pandas as pd
    import numpy as np

    main(args)
