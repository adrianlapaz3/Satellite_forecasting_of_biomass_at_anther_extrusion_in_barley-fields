"""Figures generated only from previously evaluated, saved results."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter, PercentFormatter
from .results import EXPERIMENTS, NDVI_MODELS, SEASONS, SHIFTS, name

COLORS=dict(zip(EXPERIMENTS,["tab:blue","tab:orange","tab:green","tab:red"]))
MARKERS=dict(zip(EXPERIMENTS,["o","s","^","D"]))
SEASON_STYLE={2024:("tab:blue","o"),2025:("tab:orange","o")}
UNIT=r"$\mathrm{kg\,ha^{-1}}$"


def save(fig,folder,stem,dpi=300):
    folder=Path(folder)
    fig.savefig(folder/f"{stem}.png",dpi=dpi,bbox_inches="tight",facecolor="white")
    fig.savefig(folder/f"{stem}.pdf",bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return folder/f"{stem}.png"


def horizon(h,season,folder,family="Seq2Seq",dpi=300):
    h=h[h.growingSeason.eq(season)]
    fig,axes=plt.subplots(3,2,figsize=(5.5,8),sharex=True,layout="constrained")
    for i,(metric,ax) in enumerate(zip(["R2","KGE","RRMSE","SMAPE","MBE","PBIAS"],axes.flat)):
        for e in EXPERIMENTS:
            model=e if family=="Seq2Seq" else f"LightGBM_{e}"
            f=h[h.model.eq(model)].sort_values("weeklyBin")
            ax.plot(f.weeklyBin,f[metric],color=COLORS[e],marker=MARKERS[e],ms=3,lw=1.5,ls="--",label=e)
        if metric in ("MBE","PBIAS"):
            ax.axhline(0,color="0.5",lw=.6); lo,hi=ax.get_ylim(); lim=max(abs(lo),abs(hi)); ax.set_ylim(-lim,lim)
        if metric in ("RRMSE","SMAPE"): ax.set_ylim(bottom=0)
        if metric in ("R2","KGE"): ax.set_ylim(top=1.02)
        if metric in ("RRMSE","SMAPE","PBIAS"): ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.set(ylabel=r"$R^2$" if metric=="R2" else metric,xlim=(8.5,20.5),xticks=[10,12,14,16,18,20])
        ax.tick_params(labelsize=8); ax.yaxis.label.set_size(9)
        top=ax.secondary_xaxis("top"); top.set_xticks(np.arange(8.5,21,1))
        top.set_xticklabels([str(7*b) for b in range(9,22)] if i<2 else [],rotation=45,ha="left",fontsize=7)
        if i<2: top.set_xlabel("DAS",fontsize=9)
        if i>=4: ax.set_xlabel("Bin",fontsize=9)
        if i==0: ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f"{family} NDVI forecasts — {season}",fontsize=11)
    return save(fig,folder,f"ndviHorizon_{family}_{season}",dpi)


def benchmark_horizon(h,folder,dpi=300):
    """Pooled horizon metrics with the original experiment colors and distinct model markers."""
    pooled=h[h.growingSeason.eq("Both")]
    baseline_colors={
        "Parametric_curve":"#555555",
        "Persistence":"#8c564b",
        "Climatological_mean":"#9467bd",
        "Anchored_climatology":"#17becf",
    }
    fig,axes=plt.subplots(2,1,figsize=(6,5.5),sharex=True,layout="constrained")
    for ax,metric in zip(axes,("RRMSE","KGE")):
        for model in NDVI_MODELS:
            f=pooled[pooled.model.eq(model)].sort_values("weeklyBin")
            if f.weeklyBin.tolist()!=list(range(9,21)):
                plt.close(fig)
                raise ValueError(f"Incomplete pooled horizon for {model}.")
            if model in EXPERIMENTS:
                color,style,marker=COLORS[model],"-","o"
            elif model.startswith("LightGBM_"):
                color,style,marker=COLORS[model.split("_",1)[1]],"--","^"
            else:
                color=baseline_colors[model]
                style="--" if model=="Anchored_climatology" else "-"
                marker=None
            ax.plot(f.weeklyBin,f[metric],label=name(model),color=color,
                    ls=style,marker=marker,lw=1.5,ms=3)
        ax.set(ylabel=metric,xlim=(8.5,20.5),xticks=[10,12,14,16,18,20])
        ax.tick_params(labelsize=8)
        ax.yaxis.label.set_size(9)
        if metric=="RRMSE":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    top=axes[0].secondary_xaxis("top")
    top.set_xticks(np.arange(8.5,21,1))
    top.set_xticklabels([str(b*7) for b in range(9,22)],rotation=45,ha="left",fontsize=7)
    top.set_xlabel("DAS",fontsize=9)
    axes[1].set_xlabel("Bin",fontsize=9)
    # A longer sample line makes the dash pattern visible in the PDF and PNG.
    axes[0].legend(fontsize=7,ncol=3,frameon=False,loc="upper left",
                   handlelength=3.0,columnspacing=1.1)
    return save(fig,folder,"benchmarkHorizonMetrics",dpi)


def _math_label(label):
    return {"NDVI_obs":r"$\mathrm{NDVI}_{\mathrm{obs}}$",
            "NDVI_obs + Rs_obs":r"$\mathrm{NDVI}_{\mathrm{obs}} + R_{s,\mathrm{obs}}$",
            "REG NDVI62":r"REG $\mathrm{NDVI}_{62}$",
            "REG NDVI62 + DAS Z65":r"REG $\mathrm{NDVI}_{62}+\mathrm{DAS}_{Z_{65}}$"}.get(label,label)


def biomass_scatter(main,ev,folder,dpi=300):
    rows=main[main.season.eq("Both")]
    values=ev[["DryAGB","estimatedAGB"]].to_numpy()
    lo=min(0,np.floor(values.min()/2500)*2500); hi=max(2500,np.ceil(values.max()/2500)*2500)
    paths=[]
    for family,stem in [("Seq2Seq","Seq2Seq"),("LightGBM","LightGBM"),("NDVI benchmark","NDVI_benchmarks"),
                        ("Direct regression","direct"),("Retrospective","retrospective")]:
        s=rows[rows.family.eq(family)]
        if s.empty: continue
        nrows=int(np.ceil(len(s)/2))
        fig,axes=plt.subplots(nrows,2,figsize=(7,3.5*nrows),sharex=True,sharey=True,squeeze=False,layout="constrained")
        for i,(ax,r) in enumerate(zip(axes.flat,s.itertuples())):
            f=ev[(ev.model==r.model)&(ev.seed==r.seed)&(ev.scenario==r.scenario)&(ev.dateMode==r.dateMode)]
            for season,(color,marker) in SEASON_STYLE.items():
                g=f[f.season.eq(season)]
                ax.scatter(g.estimatedAGB,g.DryAGB,s=20,c=color,marker=marker,alpha=.72,edgecolors="none",label=str(season))
            ax.plot([lo,hi],[lo,hi],"--",color=".35",lw=1,label="1:1")
            ax.text(.97,.04,f"n = {r.n}\nKGE = {r.KGE:.2f}\nRMSE = {r.RMSE:.0f}\nRRMSE = {r.RRMSE:.1f}%\nMAE = {r.MAE:.0f}\nMAPE = {r.MAPE:.1f}%",
                    transform=ax.transAxes,ha="right",va="bottom",fontsize=8,bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=2))
            ax.set(title=_math_label(r.configuration),xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
            ax.title.set_fontsize(10)
            for axis in (ax.xaxis,ax.yaxis):
                axis.set_major_locator(MaxNLocator(5)); axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(labelsize=8); ax.tick_params(axis="x",labelrotation=35)
            if i==0: ax.legend(loc="upper left",fontsize=8,frameon=False)
        for ax in list(axes.flat)[len(s):]: ax.set_visible(False)
        for i,ax in enumerate(list(axes.flat)[:len(s)]):
            if i+2>=len(s): ax.tick_params(labelbottom=True)
        fig.supxlabel(r"Estimated biomass at $Z_{65}$ ("+UNIT+")",fontsize=10)
        fig.supylabel(r"Observed biomass at $Z_{65}$ ("+UNIT+")",fontsize=10)
        fig.suptitle(f"Observed vs. estimated biomass — {family}",fontsize=12)
        paths.append(save(fig,folder,f"biomassObservedEstimated_{stem}",dpi))
    return paths


def comparison_bars(frame,folder,dpi=300):
    f=frame[(frame.season=="Both") & ~frame.model.eq("Observed_reconstructed")].copy()
    f=f.sort_values("RRMSE",ascending=False)
    palette={"Seq2Seq":"tab:blue","LightGBM":"tab:orange","Direct regression":"tab:green","NDVI benchmark":"0.55"}
    fig,ax=plt.subplots(figsize=(7,5.8),layout="constrained")
    bars=ax.barh([_math_label(x) for x in f.configuration],f.RRMSE,color=f.family.map(palette))
    ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
    ax.set(xlabel="RRMSE (%)",xlim=(0,f.RRMSE.max()*1.15))
    ax.tick_params(labelsize=8)
    return save(fig,folder,"biomassPredictiveComparison",dpi)


def endpoint(frame,folder,common,dpi=300):
    fig,axes=plt.subplots(2,3,figsize=(10,5.5),sharex=True,sharey="row",layout="constrained")
    for j,season in enumerate(SEASONS):
        g=frame[frame.season.eq(season)]
        counts=g.n; n=f"{counts.min()}" if counts.min()==counts.max() else f"{counts.min()}–{counts.max()}"
        axes[0,j].set_title(f"{season} (n = {n})",fontsize=10)
        for i,metric in enumerate(("RRMSE","PBIAS")):
            ax=axes[i,j]
            for model in EXPERIMENTS:
                s=g[g.configuration.eq(model)].sort_values("shiftDAS")
                ax.plot(s.shiftDAS,s[metric],color=COLORS[model],marker=MARKERS[model],lw=1.3,ms=3,label=model)
            ax.axvline(0,color=".4",ls=":",lw=1)
            if metric=="PBIAS": ax.axhline(0,color=".4",ls="--",lw=.7)
            ax.set_xticks(SHIFTS); ax.tick_params(labelsize=8)
            if j==0: ax.set_ylabel(f"{metric} (%)")
    axes[0,0].legend(ncol=2,fontsize=8,frameon=False)
    fig.supxlabel(r"Displacement from observed $Z_{65}$ (days)")
    fig.suptitle("Endpoint sensitivity — "+("common support" if common else "available points"))
    return save(fig,folder,"biomassEndpointSensitivity"+("_common" if common else ""),dpi)


def effective_rue(frame,rue,folder,dpi=300):
    groups=[frame.loc[frame.season.eq(y),"effectiveRUE"].dropna() for y in (2024,2025)]
    fig,ax=plt.subplots(figsize=(5.5,4),layout="constrained")
    ax.boxplot(groups,showmeans=True,meanprops=dict(marker="^",markerfacecolor="tab:green",markeredgecolor="tab:green"))
    ax.set_xticks([1,2],["2024","2025"]); ax.axhline(rue,ls="--",color="tab:blue",label=f"Fixed RUE = {rue:.2f}")
    ax.set(ylabel=r"Effective RUE ($\mathrm{g\,MJ^{-1}}$ APAR)",xlabel="Growing season")
    ax.legend(frameon=False,fontsize=8)
    return save(fig,folder,"effectiveRUE",dpi)


def weekly_trajectory(weekly,daily,cfg,folder,dpi=300):
    fig,ax=plt.subplots(figsize=(6,3.5),layout="constrained")
    ax.fill_between(weekly.endDas.to_numpy(float),weekly.p10AGB.to_numpy(float),weekly.p90AGB.to_numpy(float),
                    color="tab:green",alpha=.19,label="Pixel P10–P90 (weekly ends)")
    cutoff=cfg["forecastDAS"]; anchor=56  # Last encoder-bin anchor; transition begins thereafter.
    ax.plot(daily.loc[daily.das.le(anchor),"das"],daily.loc[daily.das.le(anchor),"meanAGB"],color="tab:green",label="Encoder-based mean")
    ax.plot(daily.loc[daily.das.between(anchor,cutoff),"das"],daily.loc[daily.das.between(anchor,cutoff),"meanAGB"],color="tab:green",ls=":",label="Interpolation transition")
    ax.plot(daily.loc[daily.das.ge(cutoff),"das"],daily.loc[daily.das.ge(cutoff),"meanAGB"],color="tab:green",ls="--",label="Forecast-based mean")
    ax.axvline(cutoff,color=".4",ls=":",lw=.8)
    z=cfg.get("medianSampledZ65Das")
    if z is not None and z<=daily.das.max(): ax.axvline(z,color=".2",ls="-.",lw=.9,label=r"Median sampled $Z_{65}$")
    ax.set(xlabel="Days after sowing",ylabel="Cumulative biomass ("+UNIT+")",ylim=(0,None))
    ax.legend(frameon=False,fontsize=8,loc="upper left")
    return save(fig,folder,"weeklyBiomassTrajectory",dpi)
