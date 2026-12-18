"""Run after installation from repository root, in the seq2seq environment."""
import importlib
from pathlib import Path
import sys
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

sys.path.insert(0,str(Path.cwd()))
s=importlib.import_module("2_Satellite_data_preparation.src.dataSplitting")
rows=[]
for season in range(2019,2027):
    for i in range(3):
        rows.append(dict(fieldId=f"{season}-{i}",growingSeason=season,
                         sowingDate=f"{season}-06-01",source="synthetic",geometry=box(100*i,0,100*i+20,20)))
fields=gpd.GeoDataFrame(rows,crs="EPSG:6933")
p,g,e,overlap=s.createTemporalFieldPartitions(fields)
s.validateTemporalPartitions(p)
assert len(p)==24
assert set(p.loc[p.partition.eq("train"),"growingSeason"])==set(range(2019,2024))
assert set(p.loc[p.partition.eq("validation"),"growingSeason"])=={2026}
assert set(p.loc[p.partition.eq("test"),"growingSeason"])=={2024,2025}
assert overlap.loc[overlap.comparison.eq("trainToValidation"),"hasIdentityOverlap"].all()
assert p[p.partition.ne("test")].groupby("spatialGroupId").partition.nunique().eq(2).all()
reordered,*_=s.createTemporalFieldPartitions(fields.sample(frac=1,random_state=12))
assert s.assignmentDigest(p)==s.assignmentDigest(reordered)
try:
    s.validateTemporalPartitions(p.assign(partition=p.partition.replace({"validation":"train"})))
except ValueError:
    pass
else:
    raise AssertionError("Wrong validation membership accepted.")
print("Temporal allocation, recurrent polygons, overlap and determinism OK")
