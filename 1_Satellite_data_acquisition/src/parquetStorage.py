"""Parquet naming, cache checks, inventory and atomic storage."""
from pathlib import Path
import os
import tempfile
import pandas as pd


dataFileSuffixes = {
    'dailyNdvi': '_dailyNdviPolygon.parquet',
    'dailyWeather': '_dailyWeatherPolygon.parquet',
    'weeklyNdvi': '_weeklyNdviPolygon.parquet',
    'weeklyWeather': '_weeklyWeatherPolygon.parquet',
}
dailyNdviColumns = ('fieldId', 'date', 'daysAfterSowing', 'pixelId', 'longitude', 'latitude', 'ndvi')


def getParquetPath(fieldId, outputDirectory, datasetName):
    fieldId = str(fieldId).strip()
    if not fieldId or fieldId in ('.', '..') or '/' in fieldId or '\\' in fieldId:
        raise ValueError('Invalid field identifier')
    return Path(outputDirectory) / f'{fieldId}{dataFileSuffixes[datasetName]}'


def getDailyNdviPolygonParquetPath(fieldId, outputDirectory):
    return getParquetPath(fieldId, outputDirectory, 'dailyNdvi')


def findCachedFieldIds(outputDirectory, datasetName):
    suffix = dataFileSuffixes[datasetName]
    return {path.name.removesuffix(suffix) for path in Path(outputDirectory).glob(f'*{suffix}') if path.is_file()}


def findMissingFieldIds(fieldIds, outputDirectory, datasetName):
    return set(map(str, fieldIds)) - findCachedFieldIds(outputDirectory, datasetName)


def findOrphanFieldIds(fieldIds, outputDirectory, datasetName):
    return findCachedFieldIds(outputDirectory, datasetName) - set(map(str, fieldIds))


def validateParquetSchema(parquetPath, expectedColumns):
    """Check readable footer, nonempty rows and expected columns; not scientific provenance."""
    import pyarrow.parquet as pq
    try:
        parquetFile = pq.ParquetFile(parquetPath)
        names = parquetFile.schema_arrow.names
        return parquetFile.metadata.num_rows > 0 and len(names) == len(expectedColumns) and set(names) == set(expectedColumns)
    except Exception:
        return False


def isDailyNdviCacheValid(fieldId, outputDirectory, validateSchema=True):
    path = getDailyNdviPolygonParquetPath(fieldId, outputDirectory)
    return path.is_file() and (not validateSchema or validateParquetSchema(path, dailyNdviColumns))


def readParquetFile(parquetPath, columns=None):
    return pd.read_parquet(parquetPath, columns=columns)


def writeParquetFile(dataFrame, parquetPath, metadata=None):
    """Replace only after a successful write and footer validation."""
    path = Path(parquetPath)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataFrame.empty:
        raise ValueError('Refusing to cache an empty DataFrame')
    fd, temporaryName = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        if metadata is None:
            dataFrame.to_parquet(temporaryName, index=False, compression='zstd')
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pandas(dataFrame, preserve_index=False)
            schemaMetadata = dict(table.schema.metadata or {})
            schemaMetadata.update(metadata)
            pq.write_table(table.replace_schema_metadata(schemaMetadata), temporaryName, compression='zstd')
            if any(pq.read_metadata(temporaryName).metadata.get(key) != value for key, value in metadata.items()):
                raise IOError('Temporary Parquet provenance validation failed')
        if not validateParquetSchema(temporaryName, dataFrame.columns):
            raise IOError('Temporary Parquet validation failed')
        os.replace(temporaryName, path)
    finally:
        Path(temporaryName).unlink(missing_ok=True)
    return path


def buildFieldDataInventory(fields, dataDirectory):
    """Inventory by filename only, including all four existing datasets."""
    columns = ['fieldId', 'sowingDate', 'cultivar', 'source']
    inventory = pd.DataFrame(fields[columns]).copy()
    inventory['fieldId'] = inventory['fieldId'].astype(str)
    for name in dataFileSuffixes:
        inventory[name] = inventory['fieldId'].isin(findCachedFieldIds(Path(dataDirectory)/name, name))
    return inventory


def summarizeFieldDataAvailability(inventory):
    return inventory.groupby("source", dropna=False).agg(
        numberOfFields=("fieldId", "size"),
        **{name: (name, "sum") for name in dataFileSuffixes}
    )
