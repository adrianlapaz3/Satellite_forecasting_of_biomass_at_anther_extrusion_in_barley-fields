"""Offline integration test for the manuscript sensitivity analysis."""
from importlib import import_module
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
bio = import_module("5_Biomass_estimation.src.biophysics")
sensitivity = import_module("5_Biomass_estimation.src.sensitivity")
tables = import_module("5_Biomass_estimation.src.manuscriptTables")


def fixture(folder):
    """Synthetic 119-point dataset with six endpoints beyond the +14-day horizon."""
    rng = np.random.default_rng(42)
    n = 119
    season = np.repeat([2024, 2025], [64, 55])
    z = np.r_[rng.integers(102, 133, 58), [133, 134, 135, 136, 137, 138],
              rng.integers(86, 133, 55)]
    points = pd.DataFrame(dict(
        PointID=np.arange(n), FieldID=[f"F{i//2}" for i in range(n)],
        season=season, z65Das=z, DryAGB=rng.uniform(4000, 11000, n),
    ))
    cfg = dict(a=.013, b=4.48, parFraction=.48, rue=2.50)
    weekly = {}
    for i, model in enumerate(sensitivity.EXPERIMENTS):
        weekly[model,42] = np.clip(np.linspace(.1,.85,21)[None,:]
                                  + rng.normal(0,.025,(n,21)) + .01*i,.05,1)
    weekly["Observed_reconstructed",-1] = weekly["E3",42].copy()
    daily = {key:bio.expand(value,bio.DAYS) for key,value in weekly.items()}
    fractions = {key:bio.greenFraction(value,cfg) for key,value in daily.items()}
    observed = rng.uniform(10,25,(n,147))
    clim = np.full((n,147),16.)
    hybrid = clim.copy()
    hybrid[:,:63] = observed[:,:63]
    scenarios = dict(hybrid=hybrid, observed=observed, climatological=clim)
    par = {name:bio.photosyntheticRadiation(rs,cfg["parFraction"]) for name,rs in scenarios.items()}
    apar = {(m,s,r):bio.absorbedRadiation(f,p) for (m,s),f in fractions.items() for r,p in par.items()}
    aapar = {key:bio.cumulativeRadiation(value) for key,value in apar.items()}
    agb = {key:bio.biomass(value,cfg["rue"]) for key,value in aapar.items()}
    result = bio.exportChain(points,weekly,daily,fractions,scenarios,par,apar,aapar,agb,folder,
                             shifts=[s for s in sensitivity.MANUSCRIPT_SHIFTS if s])
    evaluation = result.merge(points, on=tables.KEYS, validate="m:1")
    return evaluation, points, agb


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        evaluation, points, agb = fixture(folder)
        available, common, coverage, excluded = sensitivity.endpointSensitivity(evaluation,42)
        assert len(available)==84 and len(common)==84
        assert len(excluded)==6 and excluded.season.eq(2024).all()
        assert excluded.shiftDAS.eq(14).all()
        assert available.query("season=='Both' and shiftDAS==14").n.eq(113).all()
        assert available.query("season=='Both' and shiftDAS!=14").n.eq(119).all()
        assert common.query("season=='Both'").n.eq(113).all()
        assert common.query("season=='2024'").n.eq(58).all()
        assert common.query("season=='2025'").n.eq(55).all()
        for model in sensitivity.EXPERIMENTS:
            for shift in sensitivity.MANUSCRIPT_SHIFTS:
                d = points.z65Das.to_numpy()+shift
                valid = d<=146
                y = points.DryAGB.to_numpy()[valid]
                pred = agb[model,42,"hybrid"][np.flatnonzero(valid),d[valid]]
                rrmse=100*np.sqrt(np.mean((pred-y)**2))/y.mean()
                pbias=100*(pred-y).sum()/y.sum()
                row=available.query("season=='Both' and configuration==@model and shiftDAS==@shift").iloc[0]
                np.testing.assert_allclose([row.RRMSE,row.PBIAS],[rrmse,pbias])
        sensitivity.saveEndpointTables(available,common,coverage,excluded,folder)
        assert len(list(folder.glob("z65_sensitivity*.tex")))==10
        table=sensitivity.articleTable(available,"E3")
        assert table.shape==(7,9)
        assert table.loc[14,("Both","n")]==113
        assert table.loc[0,("2025","n")]==55
        text=(folder/"z65_sensitivity.tex").read_text()
        assert r"\multicolumn{3}{c}{Both Test seasons}" in text
        assert "+14 & 113" in text
        for metrics,fixed,filename in [(available,False,"available"),(common,True,"common")]:
            fig=sensitivity.plotEndpointSensitivity(metrics,common=fixed)
            assert len(fig.axes)==6
            fig.savefig(folder/f"{filename}.png",dpi=90)
            fig.savefig(folder/f"{filename}.pdf")
            plt.close(fig)
        radiation=sensitivity.radiationSensitivity(evaluation,42)
        assert radiation.shape[0]==45
        assert radiation.query("radiation=='Hybrid'").deltaRRMSE.eq(0.).all()
        # Missing shifted estimates or fabricated out-of-horizon estimates are errors.
        invalids = [evaluation.drop(evaluation.query("model=='E1' and dateMode=='shift+7'").index[:1])]
        fabricated=evaluation.copy()
        mask=fabricated.model.eq("E1")&fabricated.dateMode.eq("shift+14")&fabricated.endDas.gt(146)
        fabricated.loc[mask,"estimatedAGB"]=10000.
        invalids.append(fabricated)
        for data in invalids:
            try:
                sensitivity.endpointSensitivity(data,42)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid shifted estimates were accepted.")
        print("PASS: all four models, seven displacements, three season summaries; "
              "119 available and 113 common points; tables, figures, radiation cases, coverage checks.")
    print("Offline sensitivity checks passed.")


if __name__=="__main__":
    run()
