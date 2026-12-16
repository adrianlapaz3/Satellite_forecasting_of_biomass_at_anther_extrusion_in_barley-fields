"""Provisional field-weighted normalization, fitted on training encoder inputs only."""
import numpy as np
import pandas as pd
from .auxiliaryInputPreparation import weatherPredictorColumns, staticDescriptorColumns, encoderBins


def transformValues(values, specification):
    values = np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite input values.')
    if specification['method'] == 'log1p':
        if (values < 0).any():
            raise ValueError('Negative value in precipitation predictor.')
        return np.log1p(values)
    if specification['method'] == 'clip':
        return np.clip(values,specification['lower'],specification['upper'])
    return values


def fitNormalization(data, columns, clipPercentiles=(1,99), epsilon=1e-6):
    """Do not accept validation or test rows; weather must contain complete encoder windows."""
    if data.empty or not data.partition.eq('train').all():
        raise ValueError('Normalization requires nonempty training-only data.')
    if not 0 <= clipPercentiles[0] < clipPercentiles[1] <= 100:
        raise ValueError('Invalid clipping percentiles.')
    if 'weeklyBin' in data:
        if data.duplicated(['fieldId','weeklyBin']).any() or not data.weeklyBin.isin(encoderBins).all() or not data.groupby('fieldId').size().eq(9).all():
            raise ValueError('Expected nine unique encoder bins per field.')
    elif data.fieldId.duplicated().any():
        raise ValueError('Expected one static record per field.')
    parameters = []
    for column in columns:
        values = data[column].to_numpy(dtype=float)
        specification = {'column':column,'method':'identity'}
        if column in ('precipitation','cumulativePrecipitation'):
            specification['method'] = 'log1p'
        elif column == 'photothermalQuotient':
            specification.update(method='clip',lower=float(np.percentile(values,clipPercentiles[0])),upper=float(np.percentile(values,clipPercentiles[1])))
        transformed = transformValues(values,specification)
        deviation = float(transformed.std(ddof=0))
        specification.update(mean=float(transformed.mean()),scale=deviation if deviation >= epsilon else 1.0,constant=bool(deviation < epsilon))
        parameters.append(specification)
    return {'parameters':parameters,'numberOfTrainingFields':int(data.fieldId.nunique()),'numberOfRows':len(data),'clipPercentiles':list(clipPercentiles)}


def applyNormalization(data, normalization):
    result = data.copy()
    for specification in normalization['parameters']:
        name = specification['column']
        result[name] = ((transformValues(data[name],specification)-specification['mean'])/specification['scale']).astype(np.float32)
    return result
