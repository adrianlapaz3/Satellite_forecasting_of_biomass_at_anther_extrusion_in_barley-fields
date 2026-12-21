"""Synthetic schema/plot integration test. No research results are generated."""
from pathlib import Path
import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND","Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from importlib import import_module

source = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(source.parent))
r=import_module("7_Results.src.results")


def write_json(path,obj):
    path.write_text(json.dumps(obj),encoding="utf-8")


def make_fixture(root):
    nd=root/"3_NDVI_Seq2Seq_modelling/3_6_Model_comparison"; bd=root/"5_Biomass_estimation"; wd=root/"6_Weekly_cumulative_biomass"
    for folder in [nd/"data/tables",nd/"figures",bd/"data",wd/"data",wd/"figures"]:
        folder.mkdir(parents=True)
    def ntable(stem, rows):
        pd.DataFrame(rows).to_csv(nd/"data/tables"/f"{stem}.csv",index=False)
    def btable(stem, rows):
        pd.DataFrame(rows).to_csv(bd/"data"/f"{stem}.csv",index=False)
    def metrics(i):
        return dict(R2=.5,KGE=.65,MAE=.05,SMAPE=9,RMSE=.08,RRMSE=10+i/2,MBE=.01,PBIAS=1)
    agg=[]; horizon=[]; fields=[]; contrasts=[]; coverage=[]; seeds=[]; screening=[]
    for season,n in zip(("all","2024","2025"),(240,120,120)):
        coverage.append(dict(growingSeason=season,totalFields=20,eligibleFields=20,excludedFields=0,minimumReferences=5))
        for i,m in enumerate(r.NDVI_MODELS):
            a=dict(growingSeason=season,model=m,referenceSet="primary",role="main",count=n,**metrics(i))
            agg.append(a); horizon.extend([dict(a,weeklyBin=b,count=n//12,RRMSE=a["RRMSE"]+b/10) for b in range(9,21)])
            fields.append(dict(growingSeason=season,model=m,fields=20,meanRRMSE=a["RRMSE"],ciLower=a["RRMSE"]-1,ciUpper=a["RRMSE"]+1))
            screening.append(dict(growingSeason=season,model=m,RRMSEDifference=.1))
            if m in r.EXPERIMENTS:
                seeds.append(dict(growingSeason=season,model=m,referenceSet="primary",seeds=5,RRMSEMean=10+i,RRMSESD=.2,KGEMean=.7,KGESD=.02))
        for i,j in itertools.combinations(range(len(r.NDVI_MODELS)),2):
            contrasts.append(dict(growingSeason=season,modelA=r.NDVI_MODELS[i],modelB=r.NDVI_MODELS[j],fields=20,
                                  differenceRRMSEpp=(i-j)/2,ciLower=(i-j)/2-1,ciUpper=(i-j)/2+1))
    for stem,v in [("ndviMetricsAllReferences",agg),("ndviMetricsByBin",horizon),("ndvi_field",fields),("pairedFieldContrasts",contrasts),
                   ("fieldComparisonCoverage",coverage),("seedStatistics",seeds),("referenceScreeningSensitivity",screening)]:
        ntable(stem,v)
    protocol=dict(testConfigurationSha256="synthetic",primarySeed=42)
    write_json(nd/"data/comparisonProtocol.json",protocol)
    write_json(nd/"data/comparisonManifest.json",dict(status="complete",
        comparisonProtocolSha256=hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        tableFiles={p.relative_to(nd).as_posix():r.sha(p) for p in (nd/"data/tables").glob("*.csv")},
        figureFiles={},diagnosticStatus={"strata":"skipped","overlap":"skipped","spatialMap":{"status":"skipped"}}))
    cfg=dict(compactHash="synthetic",primarySeed=42,forecastDAS=62,lastDAS=146,rue=2.5,sensitivity={"displacementsDAS":list(r.SHIFTS)})
    write_json(bd/"data/configuration.json",cfg)
    rng=np.random.default_rng(42)
    pts=pd.DataFrame(dict(PointID=np.arange(119),FieldID=[f"A{i%34}" for i in range(64)]+[f"B{i%46}" for i in range(55)],
        season=[2024]*64+[2025]*55,DryAGB=rng.uniform(3500,11500,119),z65Das=[138]*6+[116]*113))
    catalog=[]
    for m in (*r.NDVI_MODELS,*r.DIRECT_MODELS,"Observed_reconstructed"):
        family=("Seq2Seq" if m in r.EXPERIMENTS else "LightGBM" if m.startswith("LightGBM") else
                "Direct regression" if m.startswith("REG_") else "Retrospective" if m=="Observed_reconstructed" else "NDVI benchmark")
        for scenario in (["hybrid","observed"] if family=="Retrospective" else ["direct"] if family=="Direct regression" else ["hybrid"]):
            catalog.append(dict(model=m,seed=42 if family=="Seq2Seq" else -1,
                scenario=scenario,dateMode="unused" if family=="Direct regression" and m!="REG_finalZ65" else "observed",
                family=family,configuration=r.name(m)+(" + Rs_obs" if scenario=="observed" else "")))
    ev=[]; mets=[]
    for i,cat in enumerate(catalog):
        f=pts.assign(estimatedAGB=pts.DryAGB+rng.normal(-300,900+i*20,119),**cat)
        ev.append(f)
        for season in r.SEASONS:
            g=f if season=="Both" else f[f.season.eq(int(season))]
            e=g.estimatedAGB-g.DryAGB; rmse=np.sqrt(np.mean(e**2)); y=g.DryAGB.mean()
            mets.append(dict(cat,season=season,n=len(g),R2=.5,KGE=.65,MAE=abs(e).mean(),MAPE=100*(abs(e)/g.DryAGB).mean(),
                             RMSE=rmse,RRMSE=100*rmse/y,MBE=e.mean(),PBIAS=100*e.mean()/y))
    ev=pd.concat(ev,ignore_index=True); btable("biomassMetricsLabeled",mets)
    (bd/"data/biomassEvaluation.parquet").write_text("Synthetic test stub",encoding="utf-8")
    bf=[]; bc=[]; bcover=[]
    for season in r.SEASONS:
        f=[v for v in mets if v["season"]==season and v["family"]!="Retrospective"]
        for v in f:
            z=dict(season=season,comparisonGroup="predictive",n=r.COUNTS[season],nFields=r.N_FIELDS[season],
                   configuration=v["configuration"],model=v["model"],RRMSE=v["RRMSE"],lower95=v["RRMSE"]-1,upper95=v["RRMSE"]+1)
            bf.append(z); bcover.append(dict(season=season,configuration=v["configuration"],commonN=r.COUNTS[season]))
        for a,b in itertools.combinations(f,2):
            d=a["RRMSE"]-b["RRMSE"]
            bc.append(dict(season=season,comparisonGroup="predictive",modelA=a["model"],modelB=b["model"],
                           configurationA=a["configuration"],configurationB=b["configuration"],n=r.COUNTS[season],
                           nFields=r.N_FIELDS[season],difference=d,lower95=d-1,upper95=d+1,outcome="Not resolved"))
    # The diagnostic group is independent from predictive comparisons.
    for season in r.SEASONS:
        for v in [m for m in mets if m["season"]==season and m["family"]=="Retrospective"]:
            bf.append(dict(season=season,comparisonGroup="diagnostic",n=r.COUNTS[season],nFields=r.N_FIELDS[season],
                           configuration=v["configuration"],model=v["model"],RRMSE=v["RRMSE"],lower95=v["RRMSE"]-1,upper95=v["RRMSE"]+1))
    for stem,v in [("biomassField",bf),("pairedBiomassContrasts",bc),("biomassComparisonCoverage",bcover),
                   ("biomassStrataLabeled",[dict(season="Both",stratum="Biomass",category=">7000",configuration="E1",n=60,RMSE=1200,RRMSE=16,PBIAS=-5)]),
                   ("effectiveRUE",pts[["season"]].assign(effectiveRUE=rng.uniform(1.5,3,119))),
                   ("radiationValidation",[dict(season=2024,dailyRMSE=5,n=64),dict(season=2025,dailyRMSE=5,n=55)])]:
        btable(stem,v)
    ta=[]; tc=[]; cov=[]; rad=[]
    for season,n in r.COUNTS.items():
        common=n-(6 if season in ("Both","2024") else 0)
        for delta in r.SHIFTS:
            available=common if delta==14 else n
            cov.append(dict(season=season,shiftDAS=delta,expectedN=n,availableN=available,commonN=common,excludedN=n-available))
            for ex in r.EXPERIMENTS:
                baseline=next(v for v in mets if v["season"]==season and v["model"]==ex)["RRMSE"]
                row=dict(season=season,configuration=ex,shiftDAS=delta,RRMSE=baseline+abs(delta),PBIAS=delta-5)
                ta.append(dict(row,n=available)); tc.append(dict(row,n=common))
        for ex in r.EXPERIMENTS:
            for radtype in ("Hybrid","Rs_obs","Rs_clim"):
                rad.append(dict(season=season,configuration=ex,radiation=radtype,n=n,RMSE=1200,RRMSE=20,
                                PBIAS=-5,deltaRRMSE=0,deltaPBIAS=0))
    for stem,v in [("biomassTimingSensitivity",ta),("biomassTimingSensitivityCommon",tc),
                   ("z65SensitivityCoverage",cov),("biomassRadiationSensitivity",rad)]:
        btable(stem,v)
    prefix="17999_E3_seed42_w20"
    write_json(wd/"data"/f"weeklyConfiguration_{prefix}.json",
               dict(fieldId="17999",season=2025,numberOfWeeks=20,forecastDAS=62,medianSampledZ65Das=128,
                    module5ConfigurationSha256=r.sha(bd/"data/configuration.json")))
    days=np.arange(140); daily=pd.DataFrame(dict(das=days,meanAGB=days*65.0))
    daily.to_csv(wd/"data"/f"dailyFieldSummary_{prefix}.csv",index=False)
    week=days[6::7]; pd.DataFrame(dict(week=np.arange(20),endDas=week,pixels=100,
        meanAGB=week*65.0,p10AGB=week*50.0,p90AGB=week*80.0)).to_csv(wd/"data"/f"weeklyFieldSummary_{prefix}.csv",index=False)
    fig,ax=plt.subplots(); ax.plot([0,1]); ax.set_title("Synthetic test only")
    for ext in ("png","pdf"): fig.savefig(wd/"figures"/f"weeklyCumulativeBiomass_{prefix}.{ext}")
    plt.close(fig)
    return ev


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); dest=root/"7_Results"; shutil.copytree(source,dest,ignore=shutil.ignore_patterns("__pycache__"))
        ev=make_fixture(root)
        notebook=json.loads((dest/"7_Results.ipynb").read_text())
        scope={}
        with patch.dict(os.environ,{"ARTICLE_ROOT":str(root)}), patch.object(pd,"read_parquet",return_value=ev), patch("IPython.display.display",lambda *a,**k:None):
            for i,c in enumerate(notebook["cells"]):
                if c["cell_type"]=="code":
                    code="".join(c["source"]).replace("figureDPI = 300","figureDPI = 72")
                    try: exec(compile(code,f"cell {i}","exec"),scope)
                    except Exception as exc: raise RuntimeError(f"Notebook failed at cell {i}") from exc
        manifest=json.loads((dest/"data/resultsManifest.json").read_text())
        assert manifest["status"]=="complete"
        for folder, files in manifest["outputFiles"].items():
            for file,digest in files.items():
                assert r.sha(dest/folder/file)==digest
        assert len(manifest["outputFiles"]["figures"])>=30
        assert len(manifest["outputFiles"]["tables"])>=60
        print("PASS:",{k:len(v) for k,v in manifest["outputFiles"].items()})
        # Changed NDVI output must never be accepted by the completed manifest.
        path=root/"3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/data/tables/ndviMetricsAllReferences.csv"
        path.write_text(path.read_text()+"\n")
        try: r.ndvi_data(scope["sources"])
        except ValueError as exc: assert "not verified" in str(exc)
        else: raise AssertionError("Accepted altered source.")
        print("PASS: tampered NDVI artifact rejected.")


if __name__=="__main__":
    run()
