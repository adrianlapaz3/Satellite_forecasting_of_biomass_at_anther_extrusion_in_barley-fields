"""Numeric CSV and LaTeX tabular fragments with consistent scientific notation."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

from .results import SEASONS, EXPERIMENTS, NDVI_METRICS, BIOMASS_METRICS, name

HEADERS = {"season":"Season", "growingSeason":"Season", "model":"Configuration",
           "configuration":"Configuration", "count":"n", "R2":"R²",
           "RRMSE":"RRMSE (%)", "SMAPE":"SMAPE (%)", "MAPE":"MAPE (%)",
           "PBIAS":"PBIAS (%)", "shiftDAS":"Displacement (d)", "nFields":"Fields",
           "meanRRMSE":"Field-mean RRMSE (%)", "difference":"Difference (pp)",
           "differenceRRMSEpp":"Difference (pp)", "outcome":"Outcome"}


def latex_text(value):
    special = {"R²":r"$R^2$", "NDVI_obs":r"$\mathrm{NDVI}_{\mathrm{obs}}$",
               "NDVI_obs + Rs_obs":r"$\mathrm{NDVI}_{\mathrm{obs}} + R_{s,\mathrm{obs}}$",
               "REG NDVI62":r"REG $\mathrm{NDVI}_{62}$",
               "REG NDVI62 + DAS Z65":r"REG $\mathrm{NDVI}_{62}+\mathrm{DAS}_{Z_{65}}$",
               "Rs_obs":r"$R_{s,\mathrm{obs}}$", "Rs_clim":r"$R_{s,\mathrm{clim}}$"}
    value=str(value)
    if value in special:
        return special[value]
    replacements={"&":r"\&","%":r"\%","_":r"\_","#":r"\#","$":r"\$",
                  "{":r"\{","}":r"\}","\\":r"\textbackslash{}","<":r"$<$",">":r"$>$",
                  "±":r"$\pm$","–":"--","−":"-","²":r"$^2$"}
    return "".join(replacements.get(c,c) for c in value)


def display_cell(v, digits=None):
    if pd.isna(v):
        return "--"
    if isinstance(v,(float,np.floating,int,np.integer)) and not isinstance(v,(bool,np.bool_)):
        if not np.isfinite(v):
            return "--"
        if digits is not None:
            return f"{v:.{digits}f}"
        return f"{v:.3f}" if isinstance(v,(float,np.floating)) else str(v)
    return str(v)


def decimals(metric, biomass=False):
    if metric in ("n","count","nFields","fields","expectedN","availableN","commonN","excludedN","shiftDAS","pixels"):
        return 0
    if metric in ("R2","KGE"):
        return 2
    if metric in ("MAE","RMSE","MBE"):
        return 0 if biomass else 3
    if metric in ("RRMSE","MAPE","SMAPE","PBIAS"):
        return 1
    if metric in ("difference","differenceRRMSEpp","meanRRMSE","lower95","upper95","ciLower","ciUpper","deltaRRMSE","deltaPBIAS"):
        return 2
    return None


def export(frame, folder, stem, biomass=False, headers=None):
    """Preserve numeric precision in CSV; round only the presentation."""
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    frame.to_csv(folder/f"{stem}.csv",index=False)
    labels={**HEADERS,**(headers or {})}
    fmt=pd.DataFrame({c:[display_cell(v,decimals(c,biomass)) for v in frame[c]] for c in frame})
    cols=[labels.get(c,c) for c in frame]
    align="".join("r" if pd.api.types.is_numeric_dtype(frame[c]) else "l" for c in frame)
    lines=[r"\begin{tabular}{"+align+"}", r"\hline",
           " & ".join(latex_text(c) for c in cols)+r" \\",r"\hline"]
    for row in fmt.itertuples(index=False,name=None):
        lines.append(" & ".join(latex_text(v) for v in row)+r" \\")
    lines.extend([r"\hline",r"\end{tabular}"])
    (folder/f"{stem}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    fmt.columns=cols
    return fmt


def metric_table(frame, folder, stem, biomass=False):
    if biomass:
        f=frame[["season","configuration",*BIOMASS_METRICS]].copy()
    else:
        f=frame[["growingSeason","model","count",*NDVI_METRICS]].copy()
        f["model"]=f.model.map(name)
    return export(f,folder,stem,biomass)


def ci(lo,hi):
    return f"[{lo:.2f}, {hi:.2f}]" if np.isfinite([lo,hi]).all() else "--"


def contrast_table(summary, contrasts, folder, stem, biomass=False):
    """Two-part table: configuration estimates and paired differences."""
    if biomass:
        a=summary[["configuration","n","nFields","RRMSE","lower95","upper95"]].copy()
        c=contrasts[["configurationA","configurationB","difference","lower95","upper95","outcome"]].copy()
        lo,hi="lower95","upper95"; score="RRMSE"; delta="difference"
        x,y="configurationA","configurationB"; model="configuration"
    else:
        a=summary[["model","fields","meanRRMSE","ciLower","ciUpper"]].copy()
        c=contrasts[["modelA","modelB","differenceRRMSEpp","ciLower","ciUpper"]].copy()
        lo,hi="ciLower","ciUpper"; score="meanRRMSE"; delta="differenceRRMSEpp"
        x,y="modelA","modelB"; model="model"
        c["outcome"]=np.where(c[lo].gt(0),c[y].map(name)+" lower",
                     np.where(c[hi].lt(0),c[x].map(name)+" lower","Not resolved"))
        c.loc[~c[[lo,hi]].notna().all(axis=1),"outcome"]="Insufficient support"
    a["95% CI"]=[ci(l,h) for l,h in zip(a[lo],a[hi])]
    c["Contrast"]=[f"{name(l)} − {name(r)}" for l,r in zip(c[x],c[y])]
    c["95% CI"]=[ci(l,h) for l,h in zip(c[lo],c[hi])]
    a[model]=a[model].map(name)
    af=export(a,folder,stem+"_estimates",biomass)
    cf=export(c,folder,stem+"_contrasts",biomass)
    lines=[r"\begin{tabular}{lrrl}",r"\hline",
           ("Configuration & "+("RRMSE" if biomass else "Field-mean RRMSE")+r" (\%) & 95\% CI & \\"),r"\hline"]
    for _,r in a.iterrows():
        lines.append(f"{latex_text(r[model])} & {r[score]:.2f} & {r['95% CI']} & "+r"\\")
    lines.extend([r"\hline",r"Contrast & Difference (pp) & 95\% CI & Outcome \\",r"\hline"])
    for _,r in c.iterrows():
        lines.append(f"{latex_text(r['Contrast'])} & {display_cell(r[delta],2)} & {r['95% CI']} & {latex_text(r.outcome)} "+r"\\")
    lines.extend([r"\hline",r"\end{tabular}"])
    (Path(folder)/f"{stem}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return af,cf


def endpoint_table(frame, folder, stem, model):
    f=frame[frame.configuration.eq(model)]
    w=pd.concat([f[f.season.eq(season)].set_index("shiftDAS")[["n","RRMSE","PBIAS"]]
                 for season in SEASONS],axis=1,keys=SEASONS).sort_index()
    flat=w.copy(); flat.columns=[f"{s} {m}" for s,m in w.columns]
    flat.to_csv(Path(folder)/f"{stem}.csv")
    lines=[r"\begin{tabular}{@{}r*{9}{r}@{}}",r"\hline",
           r" & \multicolumn{3}{c}{Both Test seasons} & \multicolumn{3}{c}{2024} & \multicolumn{3}{c}{2025} \\",
           r"\cline{2-4}\cline{5-7}\cline{8-10}",
           "Displacement (d) & "+" & ".join([r"$n$ & RRMSE (\%) & PBIAS (\%)"]*3)+r" \\",r"\hline"]
    for shift,row in w.iterrows():
        values=[f"{int(shift):+d}" if shift else "0"]+[display_cell(row[x],0 if x[1]=="n" else 1) for x in w.columns]
        lines.append(" & ".join(values)+r" \\")
    lines.extend([r"\hline",r"\end{tabular}"])
    (Path(folder)/f"{stem}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return w.round(1)
