"""Field-level auxiliary input audit; no pixel replication or test-fitted statistics."""
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

weatherPredictorColumns = ['meanTemperature', 'precipitation', 'solarRadiation', 'photoperiodHours', 'cumulativePrecipitation', 'cumulativeGrowingDegreeDays', 'photothermalQuotient', 'photoperiodThermalProduct']
staticDescriptorColumns = ['utmEasting', 'utmNorthing', 'sowingDayOfYear']
encoderBins = tuple(range(9))


def prepareWeatherEncoder(weeklyWeather):
    """Reject retrospectively filled encoder bins; the shared flag cannot identify the variable."""
    required = ['weeklyBin', 'isInterpolated', *weatherPredictorColumns]
    data = weeklyWeather[required].copy()
    data = data.loc[data.weeklyBin.isin(encoderBins)].sort_values('weeklyBin').reset_index(drop=True)
    if data.weeklyBin.tolist() != list(encoderBins):
        raise ValueError('Expected exactly one record for each encoder bin.')
    if not data.isInterpolated.eq(0).all():
        raise ValueError('Interpolated or invalid encoder weather flag.')
    data[weatherPredictorColumns] = data[weatherPredictorColumns].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(data[weatherPredictorColumns].to_numpy()).all():
        raise ValueError('Nonfinite encoder weather.')
    if (data[['precipitation','cumulativePrecipitation','solarRadiation','cumulativeGrowingDegreeDays']] < 0).any().any():
        raise ValueError('Negative precipitation, radiation or thermal accumulation.')
    return data[['weeklyBin', *weatherPredictorColumns]]


def prepareDailyWeather(dailyWeather):
    """Use only days 0–62 for correlation diagnostics; retain original cumulative definitions."""
    data = dailyWeather[['daysAfterSowing', *weatherPredictorColumns]].copy()
    data = data.loc[data.daysAfterSowing.between(0,62)].sort_values('daysAfterSowing')
    if data.daysAfterSowing.tolist() != list(range(63)):
        raise ValueError('Expected complete daily encoder weather.')
    data[weatherPredictorColumns] = data[weatherPredictorColumns].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(data[weatherPredictorColumns].to_numpy()).all():
        raise ValueError('Nonfinite daily weather.')
    return data


def collectWeatherInputs(partitions, acquisitionDataDirectory, includeDailyDiagnostics=True, showProgress=True):
    root = Path(acquisitionDataDirectory)
    weeklyRecords, dailyRecords, reports = [], [], []
    for field in tqdm(list(partitions.itertuples(index=False)), disable=not showProgress, desc='Inspecting auxiliary inputs'):
        fieldId = str(field.fieldId)
        metadata = dict(fieldId=fieldId, growingSeason=field.growingSeason, partition=field.partition)
        report = {**metadata, 'weeklyWeatherStatus':'notChecked', 'dailyWeatherStatus':'notRequested', 'weeklyWeatherError':'', 'dailyWeatherError':'', 'interpolatedEncoderBins':np.nan}
        for dataset, suffix, prepare, records in [('weeklyWeather','_weeklyWeatherPolygon.parquet',prepareWeatherEncoder,weeklyRecords), ('dailyWeather','_dailyWeatherPolygon.parquet',prepareDailyWeather,dailyRecords)]:
            if dataset == 'dailyWeather' and (not includeDailyDiagnostics or field.partition != 'train'):
                continue
            path = root / dataset / f'{fieldId}{suffix}'
            try:
                if not path.is_file():
                    report[dataset+'Status'] = 'missing'
                    continue
                raw = pd.read_parquet(path)
                if dataset == 'weeklyWeather':
                    report['interpolatedEncoderBins'] = int(raw.loc[raw.weeklyBin.isin(encoderBins),'isInterpolated'].eq(1).sum())
                data = prepare(raw).assign(**metadata)
                records.append(data)
                report[dataset+'Status'] = 'readable'
            except Exception as error:
                report[dataset+'Status'] = 'invalid'
                report[dataset+'Error'] = str(error)
        reports.append(report)
    def combine(records, timeColumn):
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=['fieldId','growingSeason','partition',timeColumn,*weatherPredictorColumns])
    return combine(weeklyRecords,'weeklyBin'), combine(dailyRecords,'daysAfterSowing'), pd.DataFrame(reports)


def prepareStaticInputs(partitions, staticDescriptors):
    """Retain historical descriptors, explicitly audit their availability and common CRS."""
    data = staticDescriptors[['fieldId','utmCrs',*staticDescriptorColumns]].copy()
    data['fieldId'] = data.fieldId.astype(str)
    if data.fieldId.duplicated().any():
        raise ValueError('Duplicate static descriptor field IDs.')
    data = partitions[['fieldId','growingSeason','partition','sowingDate']].merge(data,on='fieldId',how='left',validate='one_to_one')
    data[staticDescriptorColumns] = data[staticDescriptorColumns].apply(pd.to_numeric,errors='coerce')
    valid = np.isfinite(data[staticDescriptorColumns].to_numpy()).all(axis=1) & data.utmCrs.notna()
    valid &= data.sowingDayOfYear.eq(pd.to_datetime(data.sowingDate).dt.dayofyear)
    if data.loc[valid,'utmCrs'].nunique() > 1:
        raise ValueError('Static descriptors do not share one UTM CRS.')
    data['staticStatus'] = np.where(valid,'readable','missingOrInvalid')
    return data
