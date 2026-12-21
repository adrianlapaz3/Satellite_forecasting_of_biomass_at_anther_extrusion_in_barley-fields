"""Offline synthetic integration checks; run from the article root."""
from importlib import import_module
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
fieldData = import_module("6_Weekly_cumulative_biomass.src.fieldData")
weekly = import_module("6_Weekly_cumulative_biomass.src.weeklyBiomass")
viz = import_module("6_Weekly_cumulative_biomass.src.visualization")
sha = fieldData.forecast.sha


def fixture(path):
    """Synthetic compact Test field with intentionally shuffled coordinate rows."""
    from pyproj import Transformer
    geometry = import_module("1_Satellite_data_acquisition.src.fieldGeometries")
    weather = import_module("1_Satellite_data_acquisition.src.weatherDataDownload")
    from types import SimpleNamespace

    fieldId = "17999"
    sowing = pd.Timestamp("2025-05-15")
    model = path / "3_NDVI_Seq2Seq_modelling"
    compact = model / "3_1_Horizon_construction/data/compactDatasetJointDevelopmentV3"
    test = compact / "test"
    source = path / "5_Biomass_estimation/data"
    samples = path / "4_Biomass_data_acquisition/data"
    dailyNdvi = path / "1_Satellite_data_acquisition/data/dailyNdvi"
    dailyWeather = path / "1_Satellite_data_acquisition/data/dailyWeather"
    training = model / "3_3_Model_training/data/E3"
    evaluation = model / "3_4_Experiment_evaluation/data/E3"
    for folder in (test, source, samples, dailyNdvi, dailyWeather,
                   training / "seed_42", evaluation / "seed_42", path / "data",
                   source / "historicalRadiation"):
        folder.mkdir(parents=True, exist_ok=True)
    def write(p, v):
        p.write_text(json.dumps(v), encoding="utf8")
    cfg = dict(a=.013, b=4.48, parFraction=.48, rue=2.5,
               years=[1981, 2023], grid=.25, forecastDAS=62, lastDAS=146,
               primarySeed=42, interpolationAnchors=list(range(0, 141, 7)))
    write(compact / "datasetConfiguration.json", dict(
        partitionPolicy="temporalHoldout2026", partitionSeasons=fieldData.forecast.SEASONS,
        encoderBins=list(range(9)), decoderBins=list(range(9,21)), testReconstruction=False))
    cfg["compactHash"] = sha(compact/"datasetConfiguration.json")
    # An irregular field in UTM, projected back to longitude/latitude.
    inverse = Transformer.from_crs(32721, 4326, always_xy=True)
    xy = np.array([[430000, 6416000], [430300, 6416100],
                   [430440, 6415940], [430270, 6415800],
                   [430200, 6415820], [430000, 6416000]])
    lon, lat = inverse.transform(xy[:,0], xy[:,1])
    geojson = dict(type="Polygon", coordinates=[np.column_stack([lon,lat]).tolist()])
    poly = geometry.validateFieldGeometry(geojson)
    from shapely.geometry import Point
    xx, yy = np.meshgrid(np.arange(429990,430451,20), np.arange(6415790,6416111,20))
    lon, lat = inverse.transform(xx.ravel(), yy.ravel())
    mask = np.array([poly.covers(Point(a,b)) for a,b in zip(lon, lat)])
    lon, lat = lon[mask], lat[mask]
    n = len(lon)
    ids = np.arange(10,10+n)
    rng = np.random.default_rng(7)
    ids = rng.permutation(ids)
    x = np.clip(np.linspace(.08,.39,9)[None,:] + rng.normal(0,.018,(n,9)),.05,1)
    y = np.clip(np.linspace(.45,.87,12)[None,:] + rng.normal(0,.025,(n,12)),.05,1)
    for name, a in dict(pixelId=ids, fieldIndex=np.zeros(n,dtype=int),
                        ndviEncoder=x, static=np.zeros((1,3)),
                        weather=np.zeros((1,9,7))).items():
        np.save(test / f"{name}.npy", a)
    pd.DataFrame([dict(fieldId=fieldId, fieldIndex=0, partition="test", growingSeason=2025,
                       startRow=0, endRow=n, numberForecastPixels=n)]).to_csv(
        test/"fieldMetadata.csv",index=False)
    pd.DataFrame([dict(fieldId=fieldId,sowingDate=sowing.strftime("%Y-%m-%d"),
                       polygonGeoJson=json.dumps(geojson))]).to_csv(
        path/"data/fieldPolygonsGeoJson.csv",index=False)
    coords = pd.DataFrame(dict(fieldId=fieldId,pixelId=ids,longitude=lon,latitude=lat))
    pd.concat([coords,coords]).sample(frac=1,random_state=9).to_parquet(
        dailyNdvi/f"{fieldId}_dailyNdviPolygon.parquet",index=False)
    days = np.arange(147)
    dates = pd.date_range(sowing, periods=len(days))
    # Post-cutoff observed Rs is intentionally absurd: it must not be used.
    pd.DataFrame(dict(fieldId=fieldId,date=dates,daysAfterSowing=days,
                      solarRadiation=np.where(days<=62,12.0,999.0))).to_parquet(
        dailyWeather/f"{fieldId}_dailyWeatherPolygon.parquet",index=False)
    la,lo = weather.calculateWeatherCoordinates(geojson,"legacyVertexMean")
    a,b = fieldData.radiation.gridKey(SimpleNamespace(Latitude=la,Longitude=lo),cfg["grid"])
    historical = pd.date_range("1981-01-01","2023-12-31")
    pd.DataFrame(dict(date=historical,solarRadiation=16.0)).to_parquet(
        source/"historicalRadiation"/f"rad_hist_{a:+07.2f}_{b:+08.2f}_1981_2023.parquet",index=False)
    tp = dict(experiment="E3",dataProvenance={"compactConfigurationSha256":cfg["compactHash"]})
    tr = dict(status="complete",seed=42)
    write(training/"trainingProtocol.json",tp)
    write(training/"seed_42/result.json",tr)
    cfg["modelFingerprints"] = {str(f.relative_to(model)):sha(f) for f in
                             [training/"trainingProtocol.json",training/"seed_42/result.json"]}
    ep = dict(experiment="E3",compactConfigurationSha256=cfg["compactHash"],
              trainingProtocolSha256=fieldData.canonicalDigest(tp),encoderView="M3",
              modelResultSha256={"42":fieldData.canonicalDigest(tr)},
              testFileSha256={p.name:sha(p) for p in test.iterdir()})
    write(evaluation/"evaluationProtocol.json",ep)
    np.save(evaluation/"seed_42/predictions.npy",y)
    write(evaluation/"seed_42/result.json",dict(
        status="complete",seed=42,experiment="E3",forecastRows=n,
        evaluationProtocolSha256=fieldData.canonicalDigest(ep),
        artifactSha256={"predictions.npy":sha(evaluation/"seed_42/predictions.npy")}))
    pd.DataFrame(dict(PointID=[1,2],FieldID=fieldId,season=2025,SowingDate=[sowing]*2)).to_parquet(
        samples/"pointIndex.parquet",index=False)
    pd.DataFrame(dict(PointID=[1,2],z65Das=[125,132],
                      SamplingDate=sowing+pd.to_timedelta([125,132],unit="D"))).to_parquet(
        samples/"endpoints.parquet",index=False)
    cfg["pointFileSha256"]={p.name:sha(p) for p in samples.iterdir()}
    write(source/"configuration.json",cfg)
    return compact, model, source, samples, x, y, ids


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        compact, model, source, samples, x, y, ids = fixture(path)
        cfg = fieldData.loadConfiguration(source,compact)
        f,p,enc,boundary = fieldData.loadField(path,compact,"17999")
        np.testing.assert_array_equal(p.pixelId,ids)
        np.testing.assert_array_equal(enc,x)
        dec,report = fieldData.loadForecast(model,compact,f,enc,"E3",cfg)
        np.testing.assert_array_equal(dec,y)
        assert report["evaluationProtocolVerified"]
        rs,report=fieldData.hybridRadiation(path,f,np.arange(140),cfg,
                  path/"historical",source/"historicalRadiation",False)
        np.testing.assert_array_equal(rs.rs,np.r_[np.full(63,12.),np.full(77,16.)])
        chain=weekly.calculate(enc,dec,rs.rs.to_numpy(),cfg)
        np.testing.assert_array_equal(chain["ends"],np.arange(6,140,7))
        assert np.all(np.diff(chain["weeklyAGB"],axis=1)>=0)
        # Constant input has an analytically known weekly biomass.
        constant=weekly.calculate(np.full((1,9),.5),np.full((1,12),.5),
                                  np.full(140,10.),cfg)
        rate=10*cfg["rue"]*10*cfg["parFraction"]*cfg["a"]*np.exp(cfg["b"]*.5)
        np.testing.assert_allclose(constant["weeklyAGB"][0],rate*np.arange(7,141,7))
        pixels,summary,daily=weekly.tables(p,f,"E3",42,chain)
        assert len(pixels)==len(ids)*20 and summary.pixels.eq(len(ids)).all()
        assert len(daily)==140
        z,dates=fieldData.z65Marker(samples,f,cfg)
        assert z==128.5 and len(dates)==2
        fig=viz.weeklyMaps(p,chain["weeklyAGB"],boundary,z)
        assert len(fig.axes)==21 and "Z_{65}" in fig.axes[18].get_title()
        norms=[ax.collections[0].norm for ax in fig.axes[:20]]
        assert all(n is norms[0] for n in norms)
        fig.savefig(path/"weekly.png",dpi=90)
        fig.savefig(path/"weekly.pdf")
        plt.close(fig)
        fig=viz.fieldTrajectory(summary,daily,z)
        fig.savefig(path/"curve.png",dpi=90)
        plt.close(fig)
        # Check exact endpoint plus completed weeks for a partial final week.
        records=[]; finals=[]
        for experiment in ("E1","E2","E3","E4"):
            meta=dict(PointID=1,FieldID="17999",season=2025,model=experiment,seed=42)
            records.append(pd.DataFrame(dict(**meta,das=np.arange(129),apar=1.,
                               estimatedAGB=25*np.arange(1,130))))
            finals.append(dict(**meta,scenario="hybrid",dateMode="observed",endDas=128,
                               estimatedAGB=25*129))
        result=weekly.pointWeekly(pd.concat(records),pd.DataFrame(finals),2.5,42)
        assert result.isZ65.sum()==4 and not result.loc[result.isZ65,"completeWeek"].any()
        # Make sure changed compact pixel order is detected before reading forecasts.
        np.save(compact/"test/pixelId.npy",ids[::-1])
        try:
            fieldData.loadForecast(model,compact,f,enc,"E3",cfg)
        except ValueError as error:
            assert "pixelId.npy" in str(error)
        else:
            raise AssertionError("Changed pixel order was accepted.")
        print(f"PASS: {len(ids)} synthetic pixels, 20 weeks, common color scale and exact point endpoints.")
        # Optional local inspection, only synthetic and never part of deliverable.
        import os, shutil
        if os.getenv("WEEKLY_TEST_PREVIEW"):
            destination=Path(os.environ["WEEKLY_TEST_PREVIEW"])
            shutil.copyfile(path/"weekly.png",destination)
    print("Offline Module 6 checks passed.")


if __name__ == "__main__":
    run()
