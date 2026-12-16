"""Training-only correlation diagnostics and descriptive availability summaries."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .auxiliaryInputPreparation import weatherPredictorColumns, staticDescriptorColumns


def calculateCorrelationMatrices(weeklyWeather, dailyWeather, staticInputs):
    weekly = weeklyWeather.loc[weeklyWeather.partition.eq('train')].copy()
    daily = dailyWeather.loc[dailyWeather.partition.eq('train')]
    static = staticInputs.loc[staticInputs.partition.eq('train') & staticInputs.staticStatus.eq('readable')]
    centered = weekly[weatherPredictorColumns] - weekly.groupby('weeklyBin')[weatherPredictorColumns].transform('mean')
    joined = weekly.merge(static[['fieldId',*staticDescriptorColumns]],on='fieldId',validate='many_to_one')
    matrices = {'weeklyEncoder':weekly[weatherPredictorColumns].corr(), 'weeklyBinCentered':centered.corr(), 'static':static[staticDescriptorColumns].corr(), 'combinedWeekly':joined[weatherPredictorColumns+staticDescriptorColumns].corr()}
    if not daily.empty:
        matrices['dailyEncoder'] = daily[weatherPredictorColumns].corr()
    for weeklyBin, group in weekly.groupby('weeklyBin'):
        matrices[f'bin{weeklyBin}'] = group[weatherPredictorColumns].corr()
    return matrices


def plotCorrelationMatrix(matrix):
    labels = {'meanTemperature':'T','precipitation':'PP','solarRadiation':'Rs','photoperiodHours':'P','cumulativePrecipitation':'PP_ac','cumulativeGrowingDegreeDays':'GDD_ac','photothermalQuotient':'Q','photoperiodThermalProduct':'Qp','utmEasting':'E','utmNorthing':'N','sowingDayOfYear':'DOY'}
    fig, ax = plt.subplots(figsize=(8,7),constrained_layout=True)
    image = ax.imshow(matrix.to_numpy(dtype=float),cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(matrix.columns)),[labels.get(x,x) for x in matrix.columns],rotation=45,ha='right')
    ax.set_yticks(range(len(matrix.index)),[labels.get(x,x) for x in matrix.index])
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = matrix.iloc[i,j]
            ax.text(j,i,f'{value:.2f}' if np.isfinite(value) else 'NA',ha='center',va='center',color='white' if abs(value)>.65 else 'black',fontsize=9)
    fig.colorbar(image,ax=ax,label='Pearson correlation (r)',shrink=.8)
    return fig
