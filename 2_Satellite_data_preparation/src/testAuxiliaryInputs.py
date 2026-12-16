import unittest
import numpy as np
import pandas as pd
from src.auxiliaryInputPreparation import prepareWeatherEncoder, weatherPredictorColumns, prepareStaticInputs
from src.auxiliaryInputNormalization import fitNormalization, applyNormalization

class AuxiliaryTests(unittest.TestCase):
    def weather(self):
        return pd.DataFrame({'weeklyBin':range(22),'isInterpolated':0,**{name:np.arange(22,dtype=float)+1 for name in weatherPredictorColumns}})
    def testFutureInvariance(self):
        data=self.weather(); original=prepareWeatherEncoder(data)
        data.loc[data.weeklyBin>8,weatherPredictorColumns]=9999
        data.loc[data.weeklyBin>8,'isInterpolated']=1
        pd.testing.assert_frame_equal(original,prepareWeatherEncoder(data))
    def testRejectInterpolated(self):
        data=self.weather(); data.loc[8,'isInterpolated']=1
        with self.assertRaises(ValueError): prepareWeatherEncoder(data)
    def testMissingBin(self):
        with self.assertRaises(ValueError): prepareWeatherEncoder(self.weather().drop(5))
    def testNormalization(self):
        data=prepareWeatherEncoder(self.weather()).assign(fieldId='a',partition='train')
        fit=fitNormalization(data,weatherPredictorColumns)
        result=applyNormalization(data,fit)
        np.testing.assert_allclose(result[weatherPredictorColumns].mean(),0,atol=1e-6)
        np.testing.assert_allclose(result[weatherPredictorColumns].std(ddof=0),1,atol=1e-6)
        with self.assertRaises(ValueError): fitNormalization(data.assign(partition='test'),weatherPredictorColumns)
    def testStaticMissing(self):
        partitions=pd.DataFrame({'fieldId':['a','b'],'growingSeason':[2020,2024],'partition':['train','test'],'sowingDate':['2020-01-01','2024-01-01']})
        static=pd.DataFrame({'fieldId':['a'],'utmCrs':['EPSG:32721'],'utmEasting':[500000.],'utmNorthing':[6200000.],'sowingDayOfYear':[1]})
        self.assertEqual(prepareStaticInputs(partitions,static).staticStatus.tolist(),['readable','missingOrInvalid'])
