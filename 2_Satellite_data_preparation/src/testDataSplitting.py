"""Synthetic tests; run from module directory: python -m unittest discover -s tests -p 'test*.py'."""
import json
import tempfile
import unittest
from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import box, mapping
from src.fieldGeometries import loadFieldPolygons
from src.spatialOverlap import buildSpatialGroups, calculateSpatialOverlap
from src.dataSplitting import assignGroupedPartitions, createFieldPartitions, assignmentDigest, buildDataAvailability, exportPartitions


def syntheticFields(seasons=range(2019, 2026)):
    rows = []
    for season in seasons:
        for i in range(8):
            # The same locations recur; all records have different identifiers.
            x = -57.5 + i * .025
            rows.append(dict(fieldId=f"{season}-{i:02d}", growingSeason=season,
                             sowingDate=f"{season}-06-01", source="synthetic", cultivar="synthetic",
                             geometry=box(x,-34.1,x+.008,-34.092)))
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


class PartitionTests(unittest.TestCase):
    def testConnectedComponents(self):
        fields = gpd.GeoDataFrame({"fieldId":["a","b","c","d","e"], "growingSeason":[2019,2020,2021,2021,2022]},
                                  geometry=[box(0,0,10,10),box(4,0,14,10),box(8,0,18,10),box(18,0,28,10),box(1,1,2,2)],crs="EPSG:6933")
        groups, edges = buildSpatialGroups(fields, .5, 0.)
        byId = groups.set_index("fieldId").spatialGroupId
        self.assertEqual(byId.a,byId.c)  # transitive; no a-c qualifying edge
        self.assertEqual(byId.a,byId.e)  # subdivision / smaller-area denominator
        self.assertNotEqual(byId.a,byId.d)  # boundary contact only
        self.assertEqual(len(edges),3)

    def testSplitReproducibilityAndTemporalIsolation(self):
        fields = syntheticFields()
        result, groups, edges, overlap = createFieldPartitions(fields)
        reordered, *_ = createFieldPartitions(fields.sample(frac=1,random_state=123))
        self.assertEqual(assignmentDigest(result),assignmentDigest(reordered))
        altered = fields.copy()
        altered.loc[altered.growingSeason >= 2024,"geometry"] = [box(-55,-33,-54.99,-32.99)]*16
        changed, *_ = createFieldPartitions(altered)
        pd.testing.assert_frame_equal(result.loc[result.growingSeason<2024].reset_index(drop=True),changed.loc[changed.growingSeason<2024].reset_index(drop=True))
        self.assertTrue(result.loc[result.growingSeason>=2024,"partition"].eq("test").all())
        self.assertEqual(result.loc[result.growingSeason<2024].groupby("spatialGroupId").partition.nunique().max(),1)
        self.assertFalse(overlap.loc[overlap.comparison=="trainToValidation","hasIdentityOverlap"].any())
        self.assertTrue(overlap.loc[overlap.comparison=="developmentToTest","unionOverlapFraction"].gt(.99).all())

    def testSixDevelopmentSeasons(self):
        dev=[2019,2020,2021,2022,2023,2026]
        fields=syntheticFields(range(2019,2027))
        result,groups,edges,overlap=createFieldPartitions(fields,developmentSeasons=dev,testSeasons=[2024,2025])
        self.assertEqual(len(result),64)
        self.assertEqual(set(result.loc[result.partition.eq('train'),'growingSeason']),set(dev))
        self.assertEqual(set(result.loc[result.partition.eq('test'),'growingSeason']),{2024,2025})
        self.assertEqual(result.loc[result.growingSeason.isin(dev)].groupby('spatialGroupId').partition.nunique().max(),1)

    def testConfigurableStratification(self):
        fields = syntheticFields()
        for i, fieldId in enumerate(fields.fieldId):
            month = 5 if int(fieldId[-2:]) < 4 else 6
            fields.loc[i, "sowingDate"] = f"{fields.loc[i, 'growingSeason']}-{month:02d}-01"
        for strata in (None, ["growingSeason"], "growingSeason", ["growingSeason", "sowingMonth"], ["sowingMonth"]):
            with self.subTest(strata=strata):
                result, groups, edges, overlap = createFieldPartitions(fields, stratifyBy=strata)
                reordered, *_ = createFieldPartitions(fields.sample(frac=1, random_state=123), stratifyBy=strata)
                self.assertEqual(assignmentDigest(result), assignmentDigest(reordered))
                dev = result.loc[result.growingSeason < 2024]
                self.assertEqual(dev.groupby("spatialGroupId").partition.nunique().max(), 1)
                self.assertEqual(set(dev.loc[dev.partition == "train", "growingSeason"]), set(range(2019, 2024)))
                self.assertAlmostEqual(dev.partition.eq("validation").mean(), .25)
                self.assertFalse(overlap.loc[overlap.comparison == "trainToValidation", "hasIdentityOverlap"].any())
                self.assertEqual(set(overlap.comparison), {"trainToValidation", "trainToTest", "developmentToTest"})

    def testRejectGroupingThatSplitsComponents(self):
        fields = syntheticFields()
        with self.assertRaisesRegex(ValueError, "split a spatial component"):
            createFieldPartitions(fields, groupBy="fieldId")
        with self.assertRaisesRegex(ValueError, "Unknown grouping or stratification"):
            createFieldPartitions(fields, stratifyBy=["unknownColumn"])

    def testUnionCoverage(self):
        ref = gpd.GeoDataFrame({"fieldId":["a","b","c"],"growingSeason":[2019,2020,2021]},geometry=[box(0,0,5,10),box(0,0,5,10),box(5,0,10,10)],crs="EPSG:6933")
        query = gpd.GeoDataFrame({"fieldId":["d"],"growingSeason":[2024]},geometry=[box(0,0,10,10)],crs=ref.crs)
        row = calculateSpatialOverlap(ref,query).iloc[0]
        self.assertAlmostEqual(row.maximumOverlapFraction,.5)
        self.assertAlmostEqual(row.unionOverlapFraction,1.)

    def testMissingDataDoesNotAlterMembership(self):
        fields = syntheticFields()
        result, *_ = createFieldPartitions(fields)
        with tempfile.TemporaryDirectory() as folder:
            availability = buildDataAvailability(result,folder,validateFooters=False)
            self.assertEqual(len(availability),len(result))
            self.assertTrue(availability.dailyNdviStatus.eq("missing").all())
            self.assertEqual(len(result),56)

    def testCsvContract(self):
        fields = syntheticFields()
        csv = pd.DataFrame(fields.drop(columns=["geometry","growingSeason"]))
        csv["polygonGeoJson"] = [json.dumps(mapping(g)) for g in fields.geometry]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fields.csv"
            csv.to_csv(path,index=False,encoding="utf-8-sig")
            accepted,rejected = loadFieldPolygons(path)
            self.assertEqual(len(accepted),56)
            self.assertTrue(rejected.empty)
            self.assertEqual(set(accepted.growingSeason),set(range(2019,2026)))

    def testFrozenExport(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            self.skipTest("PyArrow unavailable in test environment")
        fields = syntheticFields()
        result,groups,edges,overlaps = createFieldPartitions(fields)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            metadata=root/"metadata.csv"
            metadata.write_text("synthetic")
            availability=buildDataAvailability(result,root,False)
            rejected=pd.DataFrame(columns=["fieldId","reason"])
            manifest=exportPartitions(root/"output",result,groups,edges,overlaps,availability,rejected,{"seed":42},metadata)
            self.assertEqual(manifest["assignmentSha256"],assignmentDigest(result))
            exportPartitions(root/"output",result,groups,edges,overlaps,availability,rejected,{"seed":42},metadata)
            with self.assertRaises(RuntimeError):
                exportPartitions(root/"output",result,groups,edges,overlaps,availability,rejected,{"seed":43},metadata)

if __name__=="__main__":
    unittest.main()
