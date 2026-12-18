"""Atomic, field-sharded model dataset export and bounded-memory input loader."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .forecastingDatasetConstruction import (readFieldWindows, require, experimentFeatures,
    selectedWeatherPredictors, selectedStaticDescriptors, availableWeatherPredictors,
    encoderBins, decoderBins, buildExperimentInput, fingerprintSourceFiles)


def exportForecastingDataset(sources, fields, weather, static, normalization, populationSummary,
                             correlations, destination, showProgress=True):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    require(fingerprintSourceFiles(sources['sourcePaths']) == sources['sourceFileSha256'],
            'Upstream manifest or table changed after source loading.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.forecastingDataset-',dir=destination.parent))
    try:
        (stage/'pixelTrajectories').mkdir()
        records = []
        for row in tqdm(fields.sort_values('fieldId').itertuples(index=False),total=len(fields),
                        desc='Validate NDVI and export common population',disable=not showProgress):
            if row.status != 'readable':
                continue
            # Validate every readable field, even when auxiliary availability excludes it.
            arrays = readFieldWindows(sources['reconstructionDirectory'], row)
            if not row.isCommonForecastField:
                continue
            shard = f'pixelTrajectories/{row.fieldId}.npz'
            np.savez_compressed(stage/shard, **arrays)
            records.append(dict(fieldId=row.fieldId,growingSeason=int(row.growingSeason),partition=row.partition,
                                numberForecastPixels=len(arrays['pixelId']),
                                numberSupervisedPixels=int(arrays['isSupervisedEligible'].sum()),pixelShard=shard))
        index = pd.DataFrame(records)
        require(not index.empty, 'No common forecast fields to export.')
        require(set(index.fieldId) == set(fields.loc[fields.isCommonForecastField,'fieldId']), 'Exported field population mismatch.')
        require(index.numberForecastPixels.sum()==fields.commonForecastPixels.sum() and
                index.numberSupervisedPixels.sum()==fields.commonSupervisedPixels.sum(), 'Exported pixel counts mismatch.')
        require(set(index.loc[index.numberSupervisedPixels.gt(0),'partition']) == {'train','validation','test'}
                and set(index.loc[index.partition.eq('test') & index.numberSupervisedPixels.gt(0),'growingSeason'])==set(sources['partitionManifest']['configuration']['testSeasons']),
                'Missing supervised representation in a required partition or test season.')
        index.to_csv(stage/'modelFieldIndex.csv',index=False)
        fields.to_csv(stage/'fieldEligibility.csv',index=False)
        populationSummary.to_csv(stage/'populationSummary.csv',index=False)
        weather.sort_values(['fieldId','weeklyBin']).to_parquet(stage/'weeklyWeatherNormalized.parquet',index=False,compression='zstd')
        static.sort_values('fieldId').to_parquet(stage/'staticInputsNormalized.parquet',index=False,compression='zstd')
        for name, matrix in correlations.items():
            matrix.to_csv(stage/f'correlation_{name}.csv')
        (stage/'auxiliaryNormalization.json').write_text(json.dumps(normalization,indent=2,allow_nan=False),encoding='utf-8')
        sourceFileSha256 = sources['sourceFileSha256']
        manifest = dict(protocolVersion=1, assignmentSha256=sources['partitionManifest']['assignmentSha256'],
                        selectedMethod=sources['ndviManifest']['selectedMethod'],
                        cropDomainMode=sources['ndviManifest']['cleaningConfiguration']['cropDomainMode'],
                        ndviConfiguration=sources['ndviManifest'], auxiliarySourceConfiguration=sources['auxiliaryManifest'],
                        ndviConfigurationSha256=sourceFileSha256['gapFillingConfiguration'],
                        auxiliaryConfigurationSha256=sourceFileSha256['auxiliaryConfiguration'],
                        partitionConfigurationSha256=sourceFileSha256['partitionConfiguration'],
                        sourceFileSha256=sourceFileSha256,
                        sourceFingerprintScope='upstream configuration manifests, partition table, reconstruction summary and raw auxiliary tables; not individual NDVI shards',
                        encoderBins=encoderBins,decoderBins=decoderBins,decoderReconstructed=False,
                        ndviNormalized=False,weatherPredictors=selectedWeatherPredictors,
                        excludedWeatherPredictors=[x for x in availableWeatherPredictors if x not in selectedWeatherPredictors],
                        staticDescriptors=selectedStaticDescriptors, experimentFeatures=experimentFeatures,
                        flatOrdering='NDVI bins 0–8, static features if applicable, weather row-major by bin then feature',
                        comparisonPopulation='common E4-available forecast pixels; supervised subset has >=1 primary decoder target',
                        normalizationFitFieldIds=normalization['fitFieldIds'],
                        missingTargetRepresentation='NaN plus separate Boolean masks; no decoder interpolation',
                        auxiliaryStorage='one weather matrix and static vector per field; expand at batch construction',
                        numberOfForecastPixels=int(index.numberForecastPixels.sum()),
                        numberOfSupervisedPixels=int(index.numberSupervisedPixels.sum()))
        configuration = sources['partitionManifest']['configuration']
        if configuration.get('partitionPolicy') == 'temporalHoldout2026':
            from .dataSplitting import TEMPORAL_SEASONS, validateTemporalPartitions
            validateTemporalPartitions(index)
            supervised = index.loc[index.numberSupervisedPixels.gt(0)]
            validateTemporalPartitions(supervised)
            manifest.update(partitionPolicy=configuration['partitionPolicy'],
                            partitionSeasons={p: configuration[p+'Seasons'] for p in TEMPORAL_SEASONS})
        (stage/'forecastingDatasetConfiguration.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
        require(fingerprintSourceFiles(sources['sourcePaths']) == sourceFileSha256,
                'Upstream manifest or table changed during export.')
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(stage,destination)
        return index
    finally:
        if stage.exists(): shutil.rmtree(stage)


class ForecastingDataset:
    """Load one field at a time; the caller controls batch size and split selection."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'forecastingDatasetConfiguration.json').read_text(encoding='utf-8'))
        require(self.manifest['experimentFeatures']==experimentFeatures, 'Unexpected experiment feature configuration.')
        self.index = pd.read_csv(self.directory/'modelFieldIndex.csv',dtype={'fieldId':str}).set_index('fieldId',verify_integrity=True)
        self.weather = pd.read_parquet(self.directory/'weeklyWeatherNormalized.parquet')
        self.static = pd.read_parquet(self.directory/'staticInputsNormalized.parquet').set_index('fieldId',verify_integrity=True)
        self.weather['fieldId'] = self.weather.fieldId.astype(str)
        self.static.index = self.static.index.astype(str)
        require(set(self.index.index)==set(self.weather.fieldId)==set(self.static.index), 'Auxiliary field index mismatch.')
        self.weather = {str(f):g.sort_values('weeklyBin')[selectedWeatherPredictors].to_numpy(dtype=np.float32)
                        for f,g in self.weather.groupby('fieldId')}

    def fields(self, partition, growingSeason=None, supervisedOnly=True):
        index = self.index.loc[self.index.partition.eq(partition)]
        if growingSeason is not None:
            index = index.loc[index.growingSeason.eq(growingSeason)]
        if supervisedOnly:
            index = index.loc[index.numberSupervisedPixels.gt(0)]
        return index.index.tolist()

    def iterFieldBatches(self, fieldId, experiment, batchSize=4096, representation='sequential', supervisedOnly=True):
        require(isinstance(batchSize,int) and batchSize>0, 'Invalid batch size.')
        fieldId = str(fieldId)
        record = self.index.loc[fieldId]
        with np.load(self.directory/record.pixelShard,allow_pickle=False) as file:
            arrays = {name:file[name] for name in file.files}
        rows = np.flatnonzero(arrays['isSupervisedEligible']) if supervisedOnly else np.arange(len(arrays['pixelId']))
        static = self.static.loc[fieldId,selectedStaticDescriptors].to_numpy(dtype=np.float32)
        for start in range(0,len(rows),batchSize):
            ids = rows[start:start+batchSize]
            batch = {name:array[ids] for name,array in arrays.items() if name!='ndvi'}
            batch['X'] = buildExperimentInput(arrays['ndvi'][ids],self.weather[fieldId],static,experiment,representation)
            batch['fieldId'] = fieldId
            batch['partition'] = record.partition
            batch['growingSeason'] = int(record.growingSeason)
            yield batch
