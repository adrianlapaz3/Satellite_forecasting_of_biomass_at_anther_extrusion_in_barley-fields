"""Read and validate field polygons without connecting to Earth Engine."""
import ast
import json
import math
from collections import Counter
import pandas as pd
import geopandas as gpd
from shapely.geometry import shape, mapping


def parseGeoJson(value):
    """Read a GeoJSON geometry or Feature and remove Z coordinates."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value)
    if not isinstance(value, dict):
        raise ValueError('Expected a GeoJSON object')
    if value.get('type') == 'Feature':
        value = value.get('geometry')
    if not value or value.get('type') not in ('Polygon', 'MultiPolygon'):
        raise ValueError('Expected Polygon or MultiPolygon')

    def removeZ(coordinates):
        if isinstance(coordinates[0], (int, float)):
            return list(coordinates[:2])
        return [removeZ(part) for part in coordinates]

    return {'type': value['type'], 'coordinates': removeZ(value['coordinates'])}


def validateFieldGeometry(geoJson):
    """Reject invalid shapes instead of silently changing extraction geometry."""
    geometry = shape(geoJson)
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
        raise ValueError('Empty, invalid or zero-area field geometry')
    west, south, east, north = geometry.bounds
    if not all(math.isfinite(value) for value in geometry.bounds) or not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
        raise ValueError('Invalid longitude/latitude bounds')
    return geometry


def loadFieldPolygons(csvPath, sources=None, growingSeasons=None):
    """Return validated GeoDataFrame and rejection report. Preserve original geometry coordinates."""
    fields = pd.read_csv(csvPath, encoding='utf-8-sig', dtype={'fieldId': 'string'})
    required = {'fieldId', 'sowingDate', 'cultivar', 'source', 'polygonGeoJson'}
    if not required.issubset(fields.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(fields.columns))}')
    fields['fieldId'] = fields['fieldId'].str.strip()
    fields['sowingDate'] = pd.to_datetime(fields['sowingDate'], errors='coerce')
    if sources is not None:
        fields = fields[fields['source'].isin(sources)]
    counts = Counter(fields['fieldId'].dropna())
    accepted, rejected = [], []
    for row in fields.to_dict('records'):
        fieldId = row['fieldId']
        try:
            if pd.isna(fieldId) or not fieldId or any(char in fieldId for char in '/\\') or fieldId in ('.', '..'):
                raise ValueError('Invalid field ID')
            if counts[fieldId] > 1:
                raise ValueError('Duplicate field ID')
            if pd.isna(row['sowingDate']):
                raise ValueError('Invalid sowing date')
            growingSeason = int(row['sowingDate'].year)
            if growingSeasons is not None and growingSeason not in growingSeasons:
                continue
            geoJson = parseGeoJson(row['polygonGeoJson'])
            geometry = validateFieldGeometry(geoJson)
            accepted.append({**row, 'polygonGeoJson': geoJson, 'geometry': geometry,
                             'growingSeason': growingSeason, 'sowingDate': row['sowingDate'].strftime('%Y-%m-%d')})
        except Exception as error:
            rejected.append({'fieldId': fieldId, 'reason': str(error)})
    if accepted:
        validFields = gpd.GeoDataFrame(accepted, geometry='geometry', crs='EPSG:4326')
    else:
        validFields = gpd.GeoDataFrame(columns=[*fields.columns, 'growingSeason', 'geometry'], geometry='geometry', crs='EPSG:4326')
    return validFields, pd.DataFrame(rejected, columns=['fieldId', 'reason'])


def getUtmEpsg(longitude, latitude):
    """Return the UTM EPSG code at a longitude and latitude."""
    zone = max(1, min(60, int((longitude + 180) / 6) + 1))
    return f'EPSG:{(32700 if latitude < 0 else 32600) + zone}'


def getFieldUtmEpsg(fieldGeometry):
    """Match the legacy UTM zone selection (mean of first exterior ring vertices)."""
    geoJson = parseGeoJson(fieldGeometry)
    ring = geoJson['coordinates'][0] if geoJson['type'] == 'Polygon' else geoJson['coordinates'][0][0]
    return getUtmEpsg(sum(point[0] for point in ring)/len(ring), sum(point[1] for point in ring)/len(ring))
