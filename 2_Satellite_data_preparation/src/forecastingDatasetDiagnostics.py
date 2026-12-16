"""Descriptive population and training-only predictor diagnostics."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .forecastingDatasetConstruction import (experimentFeatures, selectedWeatherPredictors,
                                             selectedStaticDescriptors)


def summarizeModelingPopulation(fields):
    columns = ['numberEligible', 'numberSupervised', 'commonForecastPixels', 'commonSupervisedPixels']
    columns += [f'{exp}{kind}Pixels' for exp in experimentFeatures for kind in ('Forecast','Supervised')]
    groups = fields.groupby(['growingSeason','partition'], observed=True)
    summary = groups[columns].sum()
    summary['numberOfFields'] = groups.size()
    for col in ['isCommonForecastField','isCommonSupervisedField','isNormalizationFitField']:
        summary[col+'Count'] = groups[col].sum()
    summary['commonForecastFraction'] = summary.commonForecastPixels / summary.numberEligible.replace(0,np.nan)
    summary['commonSupervisedFraction'] = summary.commonSupervisedPixels / summary.numberSupervised.replace(0,np.nan)
    return summary.reset_index()


def calculateSelectedCorrelations(sources, fields):
    ids = set(fields.loc[fields.isNormalizationFitField,'fieldId'])
    w = sources['weather'].loc[sources['weather'].fieldId.isin(ids)]
    s = sources['static'].loc[sources['static'].fieldId.isin(ids)]
    variables = selectedWeatherPredictors
    centered = w[variables] - w.groupby('weeklyBin')[variables].transform('mean')
    joined = w.merge(s[['fieldId',*selectedStaticDescriptors]],on='fieldId',validate='many_to_one')
    return {'weeklyEncoder':w[variables].corr(), 'weeklyBinCentered':centered.corr(),
            'combinedWeekly':joined[variables+selectedStaticDescriptors].corr(),
            'static':s[selectedStaticDescriptors].corr()}


def describeExperimentDimensions():
    rows = []
    for exp, features in experimentFeatures.items():
        nStatic = 3 if exp in ('E2','E4') else 0
        nWeather = 7 if exp in ('E3','E4') else 0
        rows.append(dict(experiment=exp, encoderBins=9, sequentialFeatures=len(features),
                         flatFeatures=9+nStatic+9*nWeather, decoderBins=12,
                         featureOrder=', '.join(features)))
    return pd.DataFrame(rows)


def plotPopulationSupport(summary):
    labels = summary.growingSeason.astype(str)+' '+summary.partition
    fig, ax = plt.subplots(figsize=(10,4.8), constrained_layout=True)
    x = np.arange(len(summary))
    ax.bar(x-.18, summary.numberSupervised, width=.36, label='NDVI supervised', color='#999999')
    ax.bar(x+.18, summary.commonSupervisedPixels, width=.36, label='Common supervised', color='#4477AA')
    ax.set(xticks=x, xticklabels=labels, ylabel='Pixel trajectories', xlabel='Growing season and partition')
    ax.tick_params(axis='x',rotation=45)
    ax.legend(frameon=False)
    return fig
