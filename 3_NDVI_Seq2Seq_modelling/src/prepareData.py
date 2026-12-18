"""Compact, aligned modeling arrays and mixed-field feature construction."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from .targetReconstruction import reconstructDevelopmentTrajectory

PARTITIONS = ('train', 'validation', 'test')
DIMENSIONS = {'E1': (1, 9), 'E2': (4, 12), 'E3': (8, 72), 'E4': (11, 75)}
ARRAY_SPEC = {
    'ndviEncoder': ('ndvi', 'float32', (9,)),
    'encoderObserved': ('encoderObserved', 'float32', (9,)),
    'isReconstructed': ('isReconstructed', 'bool', (9,)),
    'targetObserved': ('target', 'float32', (12,)),
    'targetObservedMask': ('targetMask', 'bool', (12,)),
    'targetUnfiltered': ('targetUnfiltered', 'float32', (12,)),
    'targetUnfilteredMask': ('targetUnfilteredMask', 'bool', (12,)),
    'isSupervisedEligible': ('isSupervisedEligible', 'bool', ()),
    'pixelId': ('pixelId', 'int64', ()),
    'fieldIndex': (None, 'int32', ()),
}
DEVELOPMENT_SPEC = {
    'ndviEncoderJoint': (None, 'float32', (9,)),
    'encoderJointMask': (None, 'bool', (9,)),
    'encoderCrossBoundaryMask': (None, 'bool', (9,)),
    'jointLeadingMask': (None, 'bool', (21,)),
    'jointTrailingMask': (None, 'bool', (21,)),
    'targetReconstructed': (None, 'float32', (12,)),
    'targetReconstructedMask': (None, 'bool', (12,)),
    'isTargetLeadingFill': (None, 'bool', (12,)),
    'isTargetTrailingFill': (None, 'bool', (12,)),
}
SOURCE_METADATA = ('forecastingDatasetConfiguration.json', 'auxiliaryNormalization.json',
                   'modelFieldIndex.csv', 'weeklyWeatherNormalized.parquet', 'staticInputsNormalized.parquet', 'populationSummary.csv')


def sha256File(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validateShard(arrays, record):
    """Audit one shard before copying any rows."""
    n = int(record.numberForecastPixels)
    for name, (source, dtype, tail) in ARRAY_SPEC.items():
        if source is None:
            continue
        a = arrays[source]
        if a.shape != (n, *tail) or a.dtype != np.dtype(dtype):
            raise ValueError(f'{record.fieldId}: invalid {source} shape or dtype.')
    x, obs, rec = arrays['ndvi'], arrays['encoderObserved'], arrays['isReconstructed']
    if not (np.isfinite(x).all() and np.array_equal(rec, np.isnan(obs)) and
            np.array_equal(x[~rec], obs[~rec]) and ((x >= .05) & (x <= 1)).all()):
        raise ValueError(f'{record.fieldId}: invalid encoder.')
    for value, mask in [('target','targetMask'), ('targetUnfiltered','targetUnfilteredMask')]:
        y, m = arrays[value], arrays[mask]
        if not (np.isfinite(y[m]).all() and np.isnan(y[~m]).all() and ((y[m] >= 0) & (y[m] <= 1)).all()):
            raise ValueError(f'{record.fieldId}: invalid {value}.')
    m, u = arrays['targetMask'], arrays['targetUnfilteredMask']
    sup = arrays['isSupervisedEligible']
    if (m & ~u).any() or not np.array_equal(arrays['target'][m], arrays['targetUnfiltered'][m]):
        raise ValueError(f'{record.fieldId}: inconsistent reference masks.')
    if not np.array_equal(sup, m.any(axis=1)) or int(sup.sum()) != record.numberSupervisedPixels:
        raise ValueError(f'{record.fieldId}: supervised count mismatch.')
    ids = arrays['pixelId']
    if len(np.unique(ids)) != n or (ids < 0).any():
        raise ValueError(f'{record.fieldId}: invalid pixel identifiers.')


def constructCompactDataset(dataset, destination, showProgress=True, expectedDevelopmentSummary=None):
    """Build once, atomically; retain all forecast rows and original masks.

    Memory-mapped writes avoid a large temporary RAM allocation during export.
    Training loads ordinary NumPy arrays, not per-field compressed shards.
    """
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = Path(dataset.directory)
    sourceHashes = {name: sha256File(source / name) for name in SOURCE_METADATA}
    stage = Path(tempfile.mkdtemp(prefix='.compact-', dir=destination.parent))
    summaries, horizonRows, countRows = [], [], []
    shardDigest = hashlib.sha256()
    manifest = dataset.manifest
    try:
        for partition in PARTITIONS:
            folder = stage / partition
            folder.mkdir()
            fields = dataset.index.reset_index().loc[lambda d: d.partition.eq(partition)].sort_values('fieldId')
            n = int(fields.numberForecastPixels.sum())
            if not n:
                raise ValueError(f'Empty partition: {partition}')
            spec = {**ARRAY_SPEC, **(DEVELOPMENT_SPEC if partition != 'test' else {})}
            maps = {key: np.lib.format.open_memmap(folder / f'{key}.npy', mode='w+', dtype=dtype, shape=(n, *tail))
                    for key, (_, dtype, tail) in spec.items()}
            weather = np.empty((len(fields), 9, 7), np.float32)
            static = np.empty((len(fields), 3), np.float32)
            metadata, start = [], 0
            iterator = fields.itertuples(index=False)
            if showProgress:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, total=len(fields), desc=f'Compact {partition}')
            for fieldNumber, row in enumerate(iterator):
                shard = source / row.pixelShard
                shardDigest.update(f'{partition}/{row.fieldId}:{sha256File(shard)}\n'.encode())
                with np.load(shard, allow_pickle=False) as file:
                    arrays = {key: file[key] for key in file.files}
                validateShard(arrays, row)
                end = start + len(arrays['pixelId'])
                for key, (original, _, _) in ARRAY_SPEC.items():
                    maps[key][start:end] = fieldNumber if original is None else arrays[original]
                weather[fieldNumber] = dataset.weather[str(row.fieldId)]
                static[fieldNumber] = dataset.static.loc[str(row.fieldId), manifest['staticDescriptors']].to_numpy(dtype=np.float32)
                if not np.isfinite(weather[fieldNumber]).all() or not np.isfinite(static[fieldNumber]).all():
                    raise ValueError(f'{row.fieldId}: nonfinite auxiliaries.')
                m = arrays['targetMask']
                u = arrays['targetUnfilteredMask']
                sup = arrays['isSupervisedEligible']
                summary = dict(partition=partition, fieldId=str(row.fieldId), growingSeason=int(row.growingSeason),
                               forecastPixels=len(m), supervisedPixels=int(sup.sum()), observedTargets=int(m.sum()),
                               unfilteredTargets=int(u.sum()))
                if partition != 'test':
                    reconstructed = reconstructDevelopmentTrajectory(arrays['encoderObserved'], arrays['target'], m, partition=partition)
                    for key in DEVELOPMENT_SPEC:
                        maps[key][start:end] = reconstructed[key]
                    filled = reconstructed['targetReconstructedMask']
                    leading = reconstructed['isTargetLeadingFill']
                    trailing = reconstructed['isTargetTrailingFill']
                    cross = reconstructed['encoderCrossBoundaryMask']
                    summary.update(reconstructedTargets=int(filled.sum()), leadingFills=int(leading.sum()), trailingFills=int(trailing.sum()),
                        reconstructedEncoderBins=int(reconstructed['encoderJointMask'].sum()), crossBoundaryEncoderBins=int(cross.sum()),
                        crossBoundaryTrajectories=int(cross.any(axis=1).sum()), changedEncoderBins=int((~np.isclose(reconstructed['ndviEncoderJoint'], arrays['ndvi'], rtol=0, atol=1e-6) & sup[:,None]).sum()))
                    for t in range(12):
                        horizonRows.append(dict(partition=partition, growingSeason=int(row.growingSeason), weeklyBin=t+9,
                            forecastPixels=len(m), supervisedPixels=int(sup.sum()), observedTargets=int(m[:, t].sum()),
                            unfilteredTargets=int(u[:, t].sum()), reconstructedTargets=int(filled[:, t].sum()),
                            leadingFills=int(leading[:, t].sum()), trailingFills=int(trailing[:, t].sum())))
                    for k, count in enumerate(np.bincount(m.sum(axis=1), minlength=13)):
                        countRows.append(dict(partition=partition, growingSeason=int(row.growingSeason), validTargets=k, trajectories=int(count)))
                    summaries.append(summary)
                metadata.append(dict(fieldId=str(row.fieldId), fieldIndex=fieldNumber, growingSeason=int(row.growingSeason),
                                     partition=partition, startRow=start, endRow=end, numberForecastPixels=len(m), numberSupervisedPixels=int(sup.sum())))
                start = end
            if start != n:
                raise ValueError('Row count mismatch.')
            for arr in maps.values():
                arr.flush()
            del arr, maps
            np.save(folder / 'weather.npy', weather, allow_pickle=False)
            np.save(folder / 'static.npy', static, allow_pickle=False)
            pd.DataFrame(metadata).to_csv(folder / 'fieldMetadata.csv', index=False)
        developmentSummary = pd.DataFrame(summaries)
        if expectedDevelopmentSummary is not None:
            # Reconcile the newly exported arrays with the executed Section 6 diagnostics.
            columns = {'supervisedPixels': 'supervisedSeries', 'observedTargets': 'observedDecoderValues',
                       'reconstructedTargets': 'reconstructedDecoderValues', 'trailingFills': 'decoderTrailingValues',
                       'reconstructedEncoderBins': 'reconstructedEncoderValues',
                       'crossBoundaryEncoderBins': 'crossBoundaryEncoderValues',
                       'crossBoundaryTrajectories': 'crossBoundarySeries', 'changedEncoderBins': 'changedEncoderValues'}
            actual = developmentSummary.set_index('fieldId')[list(columns)].rename(columns=columns).sort_index()
            expected = expectedDevelopmentSummary.set_index('fieldId')[list(columns.values())].sort_index()
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        developmentSummary.to_csv(stage / 'developmentFieldSummary.csv', index=False)
        for records, group, filename in [(horizonRows, ['partition','growingSeason','weeklyBin'], 'developmentHorizonSummary.csv'),
                                       (countRows, ['partition','growingSeason','validTargets'], 'developmentTargetCountSummary.csv')]:
            pd.DataFrame(records).groupby(group, as_index=False).sum(numeric_only=True).to_csv(stage / filename, index=False)
        if sourceHashes != {name: sha256File(source / name) for name in SOURCE_METADATA}:
            raise ValueError('Source metadata changed during export.')
        config = dict(protocolVersion=3, reconstructionSourceSha256=sha256File(Path(__file__).with_name('targetReconstruction.py')), sourceMetadataSha256=sourceHashes, sourceShardAggregateSha256=shardDigest.hexdigest(),
                      assignmentSha256=manifest['assignmentSha256'], cropDomainMode=manifest['cropDomainMode'],
                      encoderBins=manifest['encoderBins'], decoderBins=manifest['decoderBins'],
                      experimentFeatures=manifest['experimentFeatures'], weatherPredictors=manifest['weatherPredictors'],
                      staticDescriptors=manifest['staticDescriptors'], flatOrdering=manifest['flatOrdering'],
                      targetReconstruction=dict(partitions=['train','validation'], window='jointBins0To20', internal='linearAcrossBoundary', leading='firstObservedValue',
                          trailing='lastObservedValue', encoderViews=['causalM3','jointDevelopment'], noObservedTarget='excludeFromSupervision', maskMeaning='filledPositions'),
                      normalization='reuseUpstreamTrainFittedParameters', testReconstruction=False,
                      arrayFiles={p: sorted(f.name for f in (stage/p).glob('*.npy')) for p in PARTITIONS},
                      partitionCounts={p: int(pd.read_csv(stage/p/'fieldMetadata.csv').numberForecastPixels.sum()) for p in PARTITIONS})
        if manifest.get('partitionPolicy') == TEMPORAL_POLICY:
            if manifest.get('partitionSeasons') != TEMPORAL_SEASONS:
                raise ValueError('Unexpected temporal protocol.')
            config.update(partitionPolicy=TEMPORAL_POLICY, partitionSeasons=TEMPORAL_SEASONS)
            for partition in PARTITIONS:
                verifyTemporalFields(pd.read_csv(stage/partition/'fieldMetadata.csv'), partition)
        (stage / 'datasetConfiguration.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(stage, destination)
        return config
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class CompactDataset:
    """Read one partition into RAM once; gather auxiliaries only per batch."""
    def __init__(self, directory, partition, loadDiagnostics=False):
        if partition not in PARTITIONS:
            raise ValueError('Unknown partition.')
        self.directory = Path(directory)
        self.partition = partition
        self.configuration = json.loads((self.directory/'datasetConfiguration.json').read_text())
        folder = self.directory / partition
        self.fields = pd.read_csv(folder/'fieldMetadata.csv', dtype={'fieldId':str})
        names = ['ndviEncoder','targetObserved','targetObservedMask','isSupervisedEligible','fieldIndex','pixelId','weather','static']
        if partition != 'test':
            names += ['targetReconstructed','targetReconstructedMask','ndviEncoderJoint','encoderJointMask','encoderCrossBoundaryMask']
        if loadDiagnostics:
            names = [Path(name).stem for name in self.configuration['arrayFiles'][partition]]
        self.arrays = {name: np.load(folder/f'{name}.npy', allow_pickle=False) for name in names}
        for array in self.arrays.values():
            array.flags.writeable = False
        self.size = len(self.arrays['pixelId'])
        if self.size != int(self.fields.numberForecastPixels.sum()):
            raise ValueError('Compact row count mismatch.')

    def batch(self, rows, experiment, representation='sequential', *, encoderView='causalM3'):
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in 'iu' or (rows < 0).any() or (rows >= self.size).any():
            raise ValueError('Invalid global row indices.')
        if experiment not in DIMENSIONS or representation not in ('sequential','flat'):
            raise ValueError('Invalid experiment or representation.')
        a = self.arrays
        f = a['fieldIndex'][rows]
        if encoderView not in ('causalM3', 'jointDevelopment'):
            raise ValueError('Unknown encoder view.')
        if encoderView == 'jointDevelopment' and self.partition == 'test':
            raise ValueError('Joint development encoder is prohibited in Test.')
        x = a['ndviEncoderJoint' if encoderView == 'jointDevelopment' else 'ndviEncoder'][rows]
        if not np.isfinite(x).all():
            raise ValueError('Joint inputs require supervised development rows.')
        blocks = [x[...,None] if representation == 'sequential' else x]
        if experiment in ('E2','E4'):
            s = a['static'][f]
            blocks.append(np.broadcast_to(s[:,None,:], (len(rows),9,3)) if representation == 'sequential' else s)
        if experiment in ('E3','E4'):
            w = a['weather'][f]
            blocks.append(w if representation == 'sequential' else w.reshape(len(rows),63))
        return {'X':np.concatenate(blocks,axis=-1), 'rowIndex':rows, 'fieldIndex':f,
                **{key:a[key][rows] for key in ('pixelId','targetObserved','targetObservedMask','isSupervisedEligible','targetReconstructed','targetReconstructedMask') if key in a}}


def buildTeacherForcingInputs(encoder, reconstructedTargets):
    """Shift complete development targets by one step; never used for inference."""
    x, y = np.asarray(encoder), np.asarray(reconstructedTargets)
    if x.ndim != 3 or x.shape[1] != 9 or y.shape != (len(x),12) or not np.isfinite(y).all():
        raise ValueError('Teacher forcing requires complete development targets.')
    decoder = np.concatenate((x[:,-1,0:1], y[:,:-1]), axis=1)
    return decoder[...,None], y[...,None]


TEMPORAL_POLICY = "temporalHoldout2026"
TEMPORAL_SEASONS = {"train": [2019, 2020, 2021, 2022, 2023],
                    "validation": [2026], "test": [2024, 2025]}


def verifyTemporalFields(fields, partition):
    expected = TEMPORAL_SEASONS[partition]
    if (fields.empty or fields.fieldId.isna().any() or fields.fieldId.duplicated().any()
            or not fields.partition.eq(partition).all()
            or set(fields.growingSeason) != set(expected)):
        raise ValueError(f"{partition}: field metadata does not match {expected}.")
    if 'numberSupervisedPixels' in fields and set(fields.loc[
            fields.numberSupervisedPixels.gt(0), 'growingSeason']) != set(expected):
        raise ValueError(f"{partition}: missing supervised season.")


def verifyTemporalCompact(directory, partitions=("train", "validation")):
    """Validate the declared policy and actual field-season membership (no Test arrays)."""
    directory = Path(directory)
    configuration = json.loads((directory/"datasetConfiguration.json").read_text())
    if (configuration.get("partitionPolicy") != TEMPORAL_POLICY
            or configuration.get("partitionSeasons") != TEMPORAL_SEASONS):
        raise ValueError("Expected revised 2026 temporal holdout; regenerate the compact dataset.")
    if not isinstance(configuration.get("assignmentSha256"), str) or len(configuration["assignmentSha256"]) != 64:
        raise ValueError("Missing frozen assignment digest.")
    seen = set()
    for role in partitions:
        fields = pd.read_csv(directory/role/"fieldMetadata.csv", dtype={"fieldId":str})
        verifyTemporalFields(fields, role)
        if seen.intersection(fields.fieldId):
            raise ValueError("A field ID occurs in multiple partitions.")
        seen.update(fields.fieldId)
    return configuration
