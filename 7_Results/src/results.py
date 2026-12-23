"""Read the completed evaluations; no acquisition, inference, training or bootstrap."""
from pathlib import Path
import hashlib
import json
import shutil
import time

import numpy as np
import pandas as pd

EXPERIMENTS = ("E1", "E2", "E3", "E4")
NDVI_MODELS = (*EXPERIMENTS, *(f"LightGBM_{e}" for e in EXPERIMENTS),
               "Parametric_curve", "Persistence", "Climatological_mean", "Anchored_climatology")
DIRECT_MODELS = ("REG_final", "REG_mean", "REG_sum", "REG_apar", "REG_finalZ65")
SEASONS = ("Both", "2024", "2025")
COUNTS = dict(zip(SEASONS, (119, 64, 55)))
N_FIELDS = dict(zip(SEASONS, (80, 34, 46)))
NDVI_METRICS = ["R2", "KGE", "MAE", "SMAPE", "RMSE", "RRMSE", "MBE", "PBIAS"]
BIOMASS_METRICS = ["n", "R2", "KGE", "MAE", "MAPE", "RMSE", "RRMSE", "MBE", "PBIAS"]
SHIFTS = (-14, -7, -3, 0, 3, 7, 14)
NAMES = {
    "REG_final": "REG NDVI62", "REG_mean": "REG mean NDVI",
    "REG_sum": "REG sum NDVI", "REG_apar": "REG cumulative APAR",
    "REG_finalZ65": "REG NDVI62 + DAS Z65",
    "Observed_reconstructed": "NDVI_obs",
}


def name(model):
    return NAMES.get(model, str(model).replace("_", " "))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def columns(frame, expected, source):
    require(set(expected).issubset(frame), f"{source}: missing {sorted(set(expected)-set(frame))}")


def season_labels(frame, column):
    f = frame.copy()
    f[column] = f[column].astype(str).replace({"all": "Both"})
    require(set(f[column]).issubset(SEASONS), f"Unexpected growing seasons in {column}.")
    return f


class Sources:
    """Track every source file consumed and verify the Module 3 completion manifest."""
    def __init__(self, root, output):
        self.root = Path(root).resolve()
        self.output = Path(output)
        self.ndvi = self.root / "3_NDVI_Seq2Seq_modelling/3_6_Model_comparison"
        self.biomass = self.root / "5_Biomass_estimation"
        self.weekly = self.root / "6_Weekly_cumulative_biomass"
        self.used = {}
        self.skipped = []
        self.manifest = self.json(self.ndvi / "data/comparisonManifest.json")
        self.protocol = self.json(self.ndvi / "data/comparisonProtocol.json")
        require(self.manifest.get("status") == "complete", "Complete Module 3.6 first.")
        digest = hashlib.sha256(json.dumps(self.protocol, sort_keys=True, allow_nan=False,
                                           separators=(",", ":")).encode()).hexdigest()
        require(digest == self.manifest["comparisonProtocolSha256"], "Module 3 protocol/manifest mismatch.")
        self.config = self.json(self.biomass / "data/configuration.json")
        compatible=self.config["compactHash"] == self.protocol["testConfigurationSha256"]
        if not compatible and "analysisLineageSha256" in self.protocol:
            from importlib import import_module
            module=self.ndvi.parent
            proof=self.check(module/"analysisLineage.json")
            compatible=(sha(proof)==self.protocol["analysisLineageSha256"] and
                import_module(module.name+".src.analyticalReport").verifyLineage(
                    module,self.config["compactHash"],self.protocol["testConfigurationSha256"]))
        require(compatible,
                "Modules 3 and 5 refer to different compact datasets.")
        require(self.config["primarySeed"] == self.protocol["primarySeed"], "Primary seeds differ.")
        require(self.config["forecastDAS"] == 62 and self.config["lastDAS"] == 146,
                "Expected an issue date of 62 DAS and a 146-DAS horizon.")
        require(set(self.config["sensitivity"]["displacementsDAS"]) == set(SHIFTS),
                "Run Module 5 with all seven endpoint displacements.")
        self.seed = self.config["primarySeed"]
        self.started = time.time_ns()
        (self.output / "data/resultsManifest.json").unlink(missing_ok=True)

    def check(self, path, manifest_group=None):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the corresponding upstream notebook first.")
        digest = sha(path)
        if manifest_group:
            key = path.relative_to(self.ndvi).as_posix()
            require(self.manifest[manifest_group].get(key) == digest,
                    f"Module 3 output not verified by the completed manifest: {key}")
        self.used[path.relative_to(self.root).as_posix()] = digest
        return path

    def json(self, path):
        return json.loads(self.check(path).read_text(encoding="utf-8"))

    def csv(self, path, manifest_group=None):
        return pd.read_csv(self.check(path, manifest_group))

    def ndvi_table(self, stem):
        return self.csv(self.ndvi / "data/tables" / f"{stem}.csv", "tableFiles")

    def biomass_table(self, stem):
        return self.csv(self.biomass / "data" / f"{stem}.csv")

    def optional_ndvi(self, stem):
        relative = f"data/tables/{stem}.csv"
        if relative not in self.manifest["tableFiles"]:
            self.skipped.append(f"Module 3 table not exported: {stem}")
            return None
        return self.ndvi_table(stem)

    def copy_figure(self, source, stem, target=None, optional=False):
        target = target or stem
        folder = {"ndvi": self.ndvi, "weekly": self.weekly}[source]
        group = "figureFiles" if source == "ndvi" else None
        paths = [folder / "figures" / f"{stem}.{ext}" for ext in ("png", "pdf")]
        if optional and (not all(p.is_file() for p in paths) or
                         (group and not all(p.relative_to(folder).as_posix() in self.manifest[group] for p in paths))):
            self.skipped.append(f"Figure not available: {stem}")
            return None
        for path in paths:
            shutil.copyfile(self.check(path, group), self.output / "figures" / f"{target}{path.suffix}")
        return self.output / "figures" / f"{target}.png"

    def finalize(self):
        # The manifest describes this execution only; verify sources did not change during it.
        for relative, digest in self.used.items():
            require(sha(self.root / relative) == digest, f"Upstream source changed during reporting: {relative}")
        files = {
            folder: {p.name: sha(p) for p in sorted((self.output / folder).iterdir())
                     if p.is_file() and not p.name.startswith(".") and p.name != "resultsManifest.json"
                     and p.stat().st_mtime_ns >= self.started}
            for folder in ("data", "tables", "figures")
        }
        manifest = {"status": "complete", "primarySeed": self.seed,
                    "compactConfigurationSha256": self.protocol["testConfigurationSha256"], "biomassParentCompactSha256": self.config["compactHash"],
                    "sourceFiles": self.used, "optionalOutputsNotAvailable": self.skipped,
                    "outputFiles": files}
        path = self.output / "data/resultsManifest.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest


def ndvi_data(s):
    a = season_labels(s.ndvi_table("ndviMetricsAllReferences"), "growingSeason")
    h = season_labels(s.ndvi_table("ndviMetricsByBin"), "growingSeason")
    needed = ["growingSeason", "model", "referenceSet", "count", *NDVI_METRICS]
    for f in (a, h):
        columns(f, needed, "NDVI")
    a = a.loc[a.referenceSet.eq("primary") & a.role.ne("replicate")].copy()
    h = h.loc[h.referenceSet.eq("primary") & h.role.ne("replicate")].copy()
    for season in SEASONS:
        z = a[a.growingSeason.eq(season)]
        require(set(z.model) == set(NDVI_MODELS) and not z.model.duplicated().any(),
                f"Incomplete primary NDVI model set for {season}.")
        require(z["count"].nunique() == 1 and z["count"].min() > 0, "NDVI support differs among models.")
        for m, g in h[h.growingSeason.eq(season)].groupby("model"):
            require(sorted(g.weeklyBin.tolist()) == list(range(9, 21)), f"Incomplete decoder bins for {m}/{season}.")
            require(g["count"].sum() == z.loc[z.model.eq(m), "count"].item(), "NDVI per-bin counts do not reconcile.")
        require(set(h.loc[h.growingSeason.eq(season), "model"]) == set(NDVI_MODELS), "Missing NDVI horizon models.")
    for m in NDVI_MODELS:
        z = a[a.model.eq(m)].set_index("growingSeason")["count"]
        require(z["Both"] == z["2024"] + z["2025"], "Pooled NDVI count differs from seasonal counts.")
    return a, h


def biomass_data(s):
    a = season_labels(s.biomass_table("biomassMetricsLabeled"), "season")
    columns(a, ["season", "model", "seed", "scenario", "dateMode", "configuration", "family", *BIOMASS_METRICS], "Biomass")
    a = a.loc[((a.seed.eq(s.seed) & a.model.isin(EXPERIMENTS)) |
               (a.seed.eq(-1) & ~a.model.isin(EXPERIMENTS)))].copy()
    predictive = (a.scenario.eq("hybrid") & a.dateMode.eq("observed") & a.model.isin(NDVI_MODELS)) | (
        a.scenario.eq("direct") & a.model.isin(DIRECT_MODELS) &
        ((a.model.eq("REG_finalZ65") & a.dateMode.eq("observed")) |
         (~a.model.eq("REG_finalZ65") & a.dateMode.eq("unused"))))
    diagnostic = a.model.eq("Observed_reconstructed") & a.scenario.isin(["hybrid", "observed"]) & a.dateMode.eq("observed")
    main = a.loc[predictive | diagnostic].copy()
    for season, n in COUNTS.items():
        z = main[main.season.eq(season)]
        require(set(z.model) == set((*NDVI_MODELS, *DIRECT_MODELS, "Observed_reconstructed")) and
                len(z) == len(NDVI_MODELS)+len(DIRECT_MODELS)+2 and not z.configuration.duplicated().any(),
                f"Missing predictive or retrospective configurations for {season}; run Module 5 with benchmarks.")
        require(z.n.eq(n).all(), f"Incomplete biomass evaluation for {season}; do not compare unequal support.")
    ev = pd.read_parquet(s.check(s.biomass / "data/biomassEvaluation.parquet"))
    keys = ["PointID", "FieldID", "season"]
    design = ["model", "seed", "scenario", "dateMode"]
    columns(ev, keys + design + ["DryAGB", "estimatedAGB", "z65Das"], "Biomass evaluation")
    ev = ev.merge(main[design].drop_duplicates(), on=design, how="inner", validate="m:1")
    require(not ev.duplicated(keys + design).any(), "Duplicate biomass estimates.")
    ref = ev[keys+["DryAGB","z65Das"]].drop_duplicates()
    require(len(ref) == 119 and not ref.PointID.duplicated().any(), "Observed point identities differ across configurations.")
    require(ref.groupby("season").size().to_dict() == {2024:64, 2025:55}, "Incorrect biomass point inventory.")
    require(ref.groupby("season").FieldID.nunique().to_dict() == {2024:34, 2025:46} and ref.FieldID.nunique()==80, "Incorrect field inventory.")
    for r in main.itertuples():
        g = ev.loc[(ev.model==r.model)&(ev.seed==r.seed)&(ev.scenario==r.scenario)&(ev.dateMode==r.dateMode)]
        if r.season != "Both":
            g = g[g.season.eq(int(r.season))]
        require(len(g)==r.n and np.isfinite(g[["DryAGB","estimatedAGB"]]).all().all() and g.DryAGB.gt(0).all(),
                f"Missing estimates for {r.configuration}/{r.season}")
        e = g.estimatedAGB-g.DryAGB
        rmse = np.sqrt(np.mean(e**2)); mean = g.DryAGB.mean()
        observed = dict(RMSE=rmse, RRMSE=100*rmse/mean, MAE=abs(e).mean(),
                        MBE=e.mean(), PBIAS=100*e.mean()/mean, MAPE=100*(abs(e)/g.DryAGB).mean())
        for metric, value in observed.items():
            require(np.isclose(value, getattr(r,metric), atol=1e-5, rtol=1e-6),
                    f"Saved biomass metrics disagree with point estimates: {r.configuration}/{r.season}/{metric}")
    return main, ev


def sensitivity_data(s, main):
    a = season_labels(s.biomass_table("biomassTimingSensitivity"), "season")
    c = season_labels(s.biomass_table("biomassTimingSensitivityCommon"), "season")
    cover = season_labels(s.biomass_table("z65SensitivityCoverage"), "season")
    for season in SEASONS:
        z = cover[cover.season.eq(season)].set_index("shiftDAS")
        require(sorted(z.index.tolist()) == list(SHIFTS) and z.expectedN.eq(COUNTS[season]).all(),
                "Incomplete endpoint coverage.")
        require(z.commonN.nunique()==1 and z.commonN.iloc[0]>0 and z.availableN.between(z.commonN,z.expectedN).all(),
                "Invalid common endpoint support.")
        for frame, fixed in [(a,False),(c,True)]:
            for model in EXPERIMENTS:
                f=frame[(frame.season==season)&(frame.configuration==model)].set_index("shiftDAS")
                require(sorted(f.index.tolist())==list(SHIFTS), "Incomplete endpoint sensitivity.")
                expected=z.loc[f.index,"commonN" if fixed else "availableN"]
                require(f.n.eq(expected).all(), "Endpoint sensitivity counts disagree.")
                if not fixed:
                    base=main[(main.model==model)&(main.season==season)].iloc[0]
                    require(np.isclose(f.loc[0,"RRMSE"],base.RRMSE), "Zero displacement does not reproduce baseline.")
    return a, c, cover


def weekly_data(s, field, experiment, weeks):
    prefix = f"{field}_{experiment}_seed{s.seed}_w{weeks}"
    cfg = s.json(s.weekly / "data" / f"weeklyConfiguration_{prefix}.json")
    require(cfg["module5ConfigurationSha256"] == sha(s.biomass / "data/configuration.json"),
            "Module 6 was not produced with the current Module 5 configuration.")
    require(str(cfg["fieldId"])==str(field) and cfg["season"] in (2024,2025) and cfg["numberOfWeeks"]==weeks,
            "Weekly field selection differs from saved configuration.")
    f = s.csv(s.weekly/"data"/f"weeklyFieldSummary_{prefix}.csv").sort_values("week")
    d = s.csv(s.weekly/"data"/f"dailyFieldSummary_{prefix}.csv").sort_values("das")
    require(f.week.tolist()==list(range(weeks)) and f.endDas.tolist()==list(range(6,7*weeks,7)) and
            d.das.tolist()==list(range(7*weeks)), "Incomplete weekly biomass horizon.")
    require(f.pixels.nunique()==1 and f.pixels.min()>0 and f.meanAGB.diff().dropna().ge(-1e-7).all(),
            "Weekly summaries have invalid pixel support or accumulation.")
    require(np.allclose(d.set_index("das").loc[f.endDas,"meanAGB"], f.meanAGB), "Weekly endpoints differ from daily biomass.")
    return prefix, cfg, f, d


def best(frame, metric, maximize=False):
    values=frame[metric].dropna()
    return frame.loc[values.idxmax() if maximize else values.idxmin()]


def summarize_ndvi(a, h):
    p=a[(a.growingSeason=="Both") & a.model.isin(EXPERIMENTS)]
    low, high=p.RRMSE.min(),p.RRMSE.max()
    r=best(p,"RRMSE"); k=best(p,"KGE",True)
    q=h[(h.growingSeason=="Both") & h.model.isin(EXPERIMENTS)]
    first=q[q.weeklyBin.eq(9)].RRMSE; last=q[q.weeklyBin.eq(20)].RRMSE
    return (f"Across {int(p['count'].iloc[0]):,} observed decoder pixel-week values in the two Test seasons, "
            f"Seq2Seq RRMSE ranged from {low:.1f}% to {high:.1f}%. {r.model} had the lowest pooled RRMSE "
            f"({r.RRMSE:.1f}%), whereas {k.model} attained the highest KGE ({k.KGE:.2f}). "
            f"At bins 9 and 20, the configuration-specific RRMSE ranges were {first.min():.1f}–{first.max():.1f}% "
            f"and {last.min():.1f}–{last.max():.1f}%, respectively.")


def summarize_biomass(main):
    p=main[(main.season=="Both") & main.model.isin(EXPERIMENTS)]
    r=best(p,"RRMSE"); k=best(p,"KGE",True)
    b=main[(main.season=="Both") & ~main.model.isin((*EXPERIMENTS,"Observed_reconstructed"))]
    ref=best(b,"RRMSE")
    return (f"Across {int(p.n.iloc[0])} destructive observations, Seq2Seq RRMSE ranged from "
            f"{p.RRMSE.min():.1f}% to {p.RRMSE.max():.1f}%. {r.configuration} had the lowest RRMSE "
            f"({r.RRMSE:.1f}%), and {k.configuration} had the highest KGE ({k.KGE:.2f}). "
            f"The lowest RRMSE among the predictive benchmarks was {ref.RRMSE:.1f}% ({ref.configuration}). "
            "These are descriptive rankings; paired intervals are used to assess differences.")


def summarize_contrasts(frame, lower, upper):
    valid=frame[[lower,upper]].notna().all(axis=1)
    excludes=valid & ((frame[lower]>0)|(frame[upper]<0))
    return (f"Of {len(frame)} paired contrasts, {int(excludes.sum())} had a 95% interval entirely on one side "
            f"of zero, {int((valid & ~excludes).sum())} included zero, and {int((~valid).sum())} lacked a defined interval. "
            "Intervals are unadjusted for multiple comparisons; inclusion of zero does not establish equivalence.")
