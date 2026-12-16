"""Descriptive plots for the initial weekly NDVI availability assessment."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarizeInitialAvailability(fieldSummary):
    return (fieldSummary.groupby(['growingSeason', 'partition', 'status'], observed=True)
            .size().rename('numberOfFields').reset_index())


def plotObservationAvailability(binSummary):
    """Pixel-weighted observation availability among readable files, by season."""
    grouped = binSummary.groupby(['growingSeason', 'weeklyBin'])[['numberOfPixels', 'numberOfObservedValues']].sum()
    grouped['observedPercentage'] = 100 * grouped.numberOfObservedValues / grouped.numberOfPixels
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for season, group in grouped.reset_index().groupby('growingSeason'):
        ax.plot(group.weeklyBin, group.observedPercentage, marker='o', markersize=3, label=str(season))
    ax.axvline(8.5, color='0.5', linestyle='--', linewidth=1)
    ax.set(xlabel='Weekly bin', ylabel='Observed NDVI values (%)', xticks=range(21), ylim=(0, 100))
    if not grouped.empty:
        ax.legend(title='Growing season', frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def plotObservedBinCounts(countSummary):
    """Distribution of observed encoder bins within each season; all stored pixels."""
    counts = countSummary.groupby(['growingSeason','numberOfObservedEncoderBins']).numberOfPixels.sum().unstack(fill_value=0).reindex(columns=range(10), fill_value=0)
    shares = 100 * counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for season, row in shares.iterrows():
        ax.plot(row.index, row.values, marker='o', markersize=4, label=str(season))
    ax.set(xlabel='Observed encoder bins per pixel', ylabel='Share of pixels (%)', xticks=range(10), ylim=(0, 100))
    if not shares.empty:
        ax.legend(title='Growing season', frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def plotInitialMissingPatterns(patternSummary, maximumPatterns=12):
    """Most frequent natural patterns in Train only, before statistical cleaning."""
    counts = (patternSummary.loc[patternSummary.partition.eq('train')].groupby('missingPatternCode').numberOfPixels.sum().sort_index().sort_values(ascending=False, kind='stable'))
    leading = counts.head(maximumPatterns)
    fig, ax = plt.subplots(figsize=(9, max(3, len(leading)*.32)))
    if leading.empty:
        ax.text(.5, .5, 'No training observations available', transform=ax.transAxes, ha='center')
        ax.set_axis_off()
    else:
        matrix = np.array([[(int(code)>>i)&1 for i in range(9)] for code in leading.index])
        from matplotlib.colors import ListedColormap
        ax.imshow(matrix, aspect='auto', cmap=ListedColormap(['#4477AA','#EEAA44']), vmin=0, vmax=1)
        ax.set(xticks=range(9), xlabel='Encoder weekly bin', yticks=range(len(leading)),
               yticklabels=[f'{100*n/counts.sum():.1f}%' for n in leading], ylabel='Share of training pixels')
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color='#4477AA', label='Observed'), Patch(color='#EEAA44', label='Missing')], loc='upper center', bbox_to_anchor=(.5,-.14), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def plotEarlyThresholdEvaluation(table, minimumCapture=.80, maximumExtraExclusion=.05, selectedThreshold=None):
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.plot(table.threshold, 100*table.captureFraction, 'o-', color='#4477AA', label='F2 exclusions captured')
    ax.plot(table.threshold, 100*table.extraExclusionFraction, 'o-', color='#EEAA44', label='Additional exclusions among F2-negative pixels')
    ax.axhline(100*minimumCapture, color='#4477AA', linestyle='--', linewidth=1)
    ax.axhline(100*maximumExtraExclusion, color='#EEAA44', linestyle='--', linewidth=1)
    if selectedThreshold is not None: ax.axvline(selectedThreshold, color='0.4', linestyle=':')
    ax.set(xlabel='Early NDVI threshold (F3)', ylabel='Share of comparison population (%)', ylim=(0,100), xticks=table.threshold)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plotIqrThresholds(thresholds):
    fig, ax = plt.subplots(figsize=(9,4.5))
    x = thresholds.weeklyBin.to_numpy(dtype=float)
    ax.fill_between(x,thresholds.severeLower.to_numpy(dtype=float),thresholds.severeUpper.to_numpy(dtype=float),color='#4477AA',alpha=.12,label='Severe fences (3 IQR)')
    ax.fill_between(x,thresholds.moderateLower.to_numpy(dtype=float),thresholds.moderateUpper.to_numpy(dtype=float),color='#4477AA',alpha=.22,label='Moderate fences (1.5 IQR)')
    ax.fill_between(x,thresholds.q1.to_numpy(dtype=float),thresholds.q3.to_numpy(dtype=float),color='#4477AA',alpha=.55,label='Interquartile range')
    ax.axvline(8.5,color='0.5',linestyle='--',linewidth=1)
    ax.set(xlabel='Weekly bin',ylabel='NDVI',xticks=range(21))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plotOutlierFlags(flags):
    flagColumns = ['isNegativeNdvi', 'isOutsideModelNdviRange', 'isModerateOutlier', 'isSevereOutlier']
    counts = flags.groupby('weeklyBin')[['numberOfPixels', *flagColumns]].sum()
    shares = 100 * counts[flagColumns].div(counts.numberOfPixels.replace(0, np.nan), axis=0)
    shares = shares.rename(columns=dict(zip(flagColumns, ['Negative NDVI', 'Outside model NDVI range', 'Moderate outlier', 'Severe outlier'])))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    shares.plot.bar(stacked=True, ax=ax, color=['#6699CC', '#999999', '#EEAA44', '#CC6677'], width=.8)
    ax.axvline(8.5, color='0.5', linestyle='--', linewidth=1, label='_nolegend_')
    ax.set(xlabel='Weekly bin', ylabel='Flagged crop-domain pixels (%)')
    ax.tick_params(axis='x', rotation=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plotRetainedTrajectories(summary):
    counts=summary.loc[summary.status.eq('readable')].groupby('growingSeason')[['numberOfPixels','numberOfCropDomainPixels','numberForecastEligible','numberSupervisedEligible']].sum()
    shares=100*counts[['numberOfCropDomainPixels','numberForecastEligible','numberSupervisedEligible']].div(counts.numberOfPixels,axis=0)
    fig,ax=plt.subplots(figsize=(9,4.5))
    shares.plot.bar(ax=ax,color=['#999999','#4477AA','#228833'])
    ax.set(xlabel='Growing season',ylabel='Share of stored pixels (%)',ylim=(0,100))
    ax.tick_params(axis='x',rotation=0)
    ax.legend(['Crop-domain retained','Forecast eligible','Supervised eligible'],frameon=False,loc='lower right')
    fig.tight_layout()
    return fig


def calculateBoxplotStatistics(values, maximumDisplayedFliers=200):
    """Exact pooled quartiles and Tukey whiskers; cap only displayed flier markers."""
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if maximumDisplayedFliers < 0:
        raise ValueError('maximumDisplayedFliers must be nonnegative.')
    if not len(values):
        return dict(numberOfObservations=0, q1=np.nan, med=np.nan, q3=np.nan,
                    whislo=np.nan, whishi=np.nan, minimum=np.nan, maximum=np.nan,
                    numberOfFliers=0, numberOfNegativeValues=0, fliers=[])
    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    central = values[(values >= lower) & (values <= upper)]
    # Tukey whiskers never extend inside the box (including interpolated quartiles).
    whislo = min(float(q1), float(central.min())) if len(central) else float(q1)
    whishi = max(float(q3), float(central.max())) if len(central) else float(q3)
    fliers = values[(values < whislo) | (values > whishi)]
    numberOfFliers = len(fliers)
    if maximumDisplayedFliers == 0:
        fliers = np.empty(0, dtype=np.float32)
    elif numberOfFliers > maximumDisplayedFliers:
        # Deterministic rank-spaced display, including extremes when cap >= 2.
        fliers = np.sort(fliers)[np.linspace(0, numberOfFliers - 1, maximumDisplayedFliers, dtype=int)]
    return dict(numberOfObservations=len(values), q1=float(q1), med=float(med), q3=float(q3),
                whislo=whislo, whishi=whishi, minimum=float(values.min()), maximum=float(values.max()),
                numberOfFliers=numberOfFliers, numberOfNegativeValues=int((values < 0).sum()), fliers=fliers.tolist())


def collectNdviDistributionStatistics(cleanedFieldSummary, weeklyNdviDirectory, fittedCleaning,
                                      maximumDisplayedFliers=200, showProgress=True):
    """Reapply frozen cleaning field by field; pool values for one subset at a time.

    Both stages use the same crop-domain-retained field/pixel IDs, before later eligibility rules. Before-cleaning
    observations are recovered from the weekly source, without historical fills.
    After-cleaning encoder values and decoder reference targets are observed only.
    No cleaning parameters are estimated here and no input files are written.
    """
    from tqdm.auto import tqdm
    from .dataCleaning import readObservedField, cleanObservedField, referenceBins

    readable = cleanedFieldSummary.loc[cleanedFieldSummary.status.eq('readable')].copy()
    if readable.fieldId.duplicated().any():
        raise ValueError('Duplicate readable field IDs.')
    if readable.empty:
        raise ValueError('No readable fields available for distribution diagnostics.')
    records = []
    for partition in ('train', 'validation', 'test'):
        fields = readable.loc[readable.partition.eq(partition)].sort_values('fieldId')
        if fields.empty:
            raise ValueError(f'No readable fields in {partition}.')
        samples = {(stage, weeklyBin): [] for stage in ('before', 'after') for weeklyBin in referenceBins}
        eligibleCount = 0
        for field in tqdm(fields.itertuples(index=False), total=len(fields), disable=not showProgress,
                          desc=f'Observed NDVI distributions: {partition}', unit='field'):
            observed = readObservedField(field.fieldId, weeklyNdviDirectory)
            cleaned, eligibility = cleanObservedField(observed, partition, fittedCleaning)
            eligibleIds = eligibility.loc[eligibility.isCropDomainEligible, 'pixelId']
            if len(eligibleIds) != int(field.numberOfCropDomainPixels):
                raise ValueError(f'Crop-domain membership changed for field {field.fieldId}; rerun cleaning.')
            eligibleCount += len(eligibleIds)
            selected = cleaned.loc[cleaned.pixelId.isin(eligibleIds)]
            if selected.loc[selected.wasPreviouslyInterpolated, ['ndviObserved', 'ndviCleaned']].notna().any().any():
                raise AssertionError('Historically interpolated values must not enter distributions.')
            for weeklyBin, group in selected.groupby('weeklyBin', sort=False):
                before = group.ndviObserved.to_numpy(dtype=np.float32)
                after = group.ndviCleaned.to_numpy(dtype=np.float32)
                validAfter = np.isfinite(after)
                if not np.array_equal(before[validAfter], after[validAfter]):
                    raise AssertionError('Cleaning changed observed NDVI values rather than masking them.')
                if weeklyBin >= 9:
                    if not np.array_equal(validAfter, group.isReferenceTarget.to_numpy(dtype=bool)):
                        raise AssertionError('Decoder reference target mask mismatch.')
                    flags = group[['isNegativeNdvi', 'isOutsideModelNdviRange', 'isModerateOutlier', 'isSevereOutlier']].any(axis=1).to_numpy()
                    if not np.array_equal(np.where(flags, np.nan, before), after, equal_nan=True):
                        raise AssertionError('Decoder treatment does not match the frozen cleaning flags.')
                    if not np.array_equal(np.isfinite(before) & (before >= 0), group.isReferenceTargetUnfiltered.to_numpy(dtype=bool)):
                        raise AssertionError('Unfiltered decoder reference mask mismatch.')
                for stage, values in (('before', before), ('after', after)):
                    valid = values[np.isfinite(values)]
                    if len(valid):
                        samples[(stage, int(weeklyBin))].append(valid)
        for (stage, weeklyBin), chunks in samples.items():
            values = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
            statistics = calculateBoxplotStatistics(values, maximumDisplayedFliers)
            records.append(dict(partition=partition, stage=stage, weeklyBin=weeklyBin,
                                numberCropDomainPixels=eligibleCount, **statistics))
            chunks.clear()
        del samples
    return pd.DataFrame(records)


def plotNdviDistributionsBeforeAfterCleaning(statistics):
    """Six panels using exact observed-value summaries and matched crop-domain pixels."""
    from matplotlib.patches import Patch

    colorEncoder, colorDecoder, colorEdge = '#C2D9E9', '#F4DBBD', '#666666'
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True, sharey=True)
    lowerLimit = 0.  # Negative observations remain in before-cleaning statistics, not the viewport.
    for i, (partition, label) in enumerate((('train', 'Training'), ('validation', 'Validation'), ('test', 'Test'))):
        for j, stage in enumerate(('before', 'after')):
            ax = axes[i, j]
            subset = statistics.loc[statistics.partition.eq(partition) & statistics.stage.eq(stage)].sort_values('weeklyBin')
            subset = subset.loc[subset.numberOfObservations.gt(0)]
            boxes = subset[['q1','med','q3','whislo','whishi','fliers']].to_dict('records')
            if boxes:
                artists = ax.bxp(boxes, positions=subset.weeklyBin.tolist(), widths=.65,
                                 patch_artist=True, manage_ticks=False, showfliers=True,
                                 boxprops=dict(edgecolor=colorEdge, linewidth=.75),
                                 medianprops=dict(color='#333333', linewidth=.9),
                                 whiskerprops=dict(color=colorEdge, linewidth=.65),
                                 capprops=dict(color=colorEdge, linewidth=.65),
                                 flierprops=dict(marker='.', markersize=1.4, markeredgecolor='#777777', alpha=.22))
                for box, weeklyBin in zip(artists['boxes'], subset.weeklyBin):
                    box.set_facecolor(colorEncoder if weeklyBin < 9 else colorDecoder)
            else:
                ax.text(.5, .5, 'No eligible observations', ha='center', va='center', transform=ax.transAxes)
            ax.axvline(8.5, color='0.6', linestyle='--', linewidth=.7)
            ax.set(xlim=(-.6, 20.6), ylim=(lowerLimit, 1.02), xticks=range(21), yticks=np.linspace(0., 1., 6))
            ax.grid(axis='y', color='0.9', linewidth=.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis='both', labelsize=9, length=3)
            if i < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Weekly bin')
                ax.tick_params(axis='x', labelrotation=45)
        axes[i, 0].set_ylabel('NDVI')
        axes[i, 0].text(-.23, .5, label, transform=axes[i, 0].transAxes,
                        rotation=90, ha='center', va='center', fontsize=11)
    axes[0, 0].set_title('Before observation cleaning')
    axes[0, 1].set_title('After observation cleaning')
    fig.legend(handles=[Patch(facecolor=colorEncoder, edgecolor=colorEdge, label='Encoder'),
                        Patch(facecolor=colorDecoder, edgecolor=colorEdge, label='Decoder')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .015))
    fig.subplots_adjust(left=.14, right=.99, top=.95, bottom=.105, hspace=.15, wspace=.09)
    fig.align_ylabels(axes[:, 0])
    return fig
