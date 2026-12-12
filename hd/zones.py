"""Зоны Алматы и их признаки из открытых данных.

Зона = шестиугольник H3 разрешения 8 (≈0,74 км², ребро ≈ 460 м) внутри границ 8 районов города (OSM).
Для каждой зоны считаются:
  * инфраструктура из OSM: метро, ж/д вокзалы, аэропорт, остановки, офисы, магазины, кафе, бары,
    вузы, школы, больницы, парки, рынки, гостиницы, промзоны;
  * жилой фонд из OSM-зданий: площадь застройки по габаритному прямоугольнику × этажность;
  * люди: население района (2019) распределено по зонам пропорционально жилой площади
    (дасиметрический метод), средняя зарплата района (Q3 2024) — одна на все зоны района.

Источники и допущения описаны в data/README.md.
"""
from __future__ import annotations

import gzip
import io
import json
import math
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import polygonize, unary_union

RES = 8
CENTER = (43.2381, 76.9452)  # площадь Республики
AIRPORT = (43.3466, 77.0121)  # пассажирский терминал T1

# этажность по умолчанию, если в OSM нет building:levels
DEFAULT_LEVELS = {'apartments': 5, 'residential': 5, 'dormitory': 5, 'house': 1, 'detached': 1,
                  'semidetached_house': 1, 'terrace': 2}
RESIDENTIAL = set(DEFAULT_LEVELS) | {'yes'}
PRIVATE = {'house', 'detached', 'semidetached_house', 'terrace'}
COMMERCIAL = {'commercial', 'office', 'retail', 'supermarket', 'industrial', 'warehouse', 'mall'}


def km(lat1, lon1, lat2, lon2):
    """Расстояние по сфере, км (работает и с массивами numpy)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- районы
def district_polygons(raw: Path) -> dict[int, Polygon | MultiPolygon]:
    """Собирает полигоны районов из OSM-relation (outer-линии -> polygonize)."""
    out = {}
    for rel in json.loads((raw / 'osm_districts.json').read_text())['elements']:
        outer, inner = [], []
        for m in rel['members']:
            if m['type'] != 'way' or 'geometry' not in m:
                continue
            line = LineString([(p['lon'], p['lat']) for p in m['geometry']])
            (inner if m.get('role') == 'inner' else outer).append(line)
        poly = unary_union(list(polygonize(unary_union(outer))))
        if inner:
            poly = poly.difference(unary_union(list(polygonize(unary_union(inner)))))
        out[rel['id']] = poly
    return out


def _cells(poly) -> set[str]:
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    cells = set()
    for p in parts:
        shell = [(y, x) for x, y in p.exterior.coords]
        holes = [[(y, x) for x, y in r.coords] for r in p.interiors]
        cells |= set(h3.polygon_to_cells(h3.LatLngPoly(shell, *holes), RES))
    return cells


# ---------------------------------------------------------------- объекты OSM
def _poi_category(t: dict) -> str | None:
    a = t.get('amenity')
    if t.get('station') == 'subway':
        return 'metro'
    if t.get('railway') in ('station', 'halt'):
        return 'rail'
    if t.get('aeroway') == 'terminal':
        return None if 'cargo' in t.get('name', '').lower() else 'airport'
    if a in ('university', 'college'):
        return 'edu'
    if a in ('school', 'kindergarten'):
        return 'school'
    if a in ('hospital', 'clinic'):
        return 'health'
    if a in ('restaurant', 'cafe', 'fast_food'):
        return 'food'
    if a in ('bar', 'pub', 'nightclub'):
        return 'night'
    if a == 'marketplace':
        return 'market'
    if a == 'bus_station':
        return 'bus_station'
    if a in ('cinema', 'theatre'):
        return 'culture'
    if t.get('highway') == 'bus_stop':
        return 'bus_stop'
    if t.get('shop') == 'mall':
        return 'mall'
    if 'shop' in t:
        return 'shop'
    if 'office' in t:
        return 'office'
    if t.get('leisure') == 'park':
        return 'park'
    if t.get('leisure') in ('stadium', 'sports_centre'):
        return 'sport'
    if t.get('tourism') == 'hotel':
        return 'hotel'
    if t.get('tourism') in ('attraction', 'museum'):
        return 'culture'
    if t.get('landuse') == 'industrial':
        return 'industrial'
    if t.get('landuse') in ('commercial', 'retail'):
        return 'commercial_area'
    return None


def pois(raw: Path) -> pd.DataFrame:
    rows = []
    for e in json.loads((raw / 'osm_pois.json').read_text())['elements']:
        c = e.get('center') or {'lat': e.get('lat'), 'lon': e.get('lon')}
        cat = _poi_category(e.get('tags', {}))
        if cat and c['lat'] is not None:
            rows.append((e['type'], e['id'], cat, e['tags'].get('name', ''), c['lat'], c['lon']))
    df = pd.DataFrame(rows, columns=['osm_type', 'osm_id', 'cat', 'name', 'lat', 'lon'])
    # одна станция бывает и точкой, и линией: склеиваю одинаковые названия в радиусе 300 м
    keep = []
    for cat, g in df.groupby('cat'):
        if cat in ('metro', 'rail', 'airport'):
            seen = []
            for _, r in g.iterrows():
                if any(r['name'] == s['name'] and km(r.lat, r.lon, s.lat, s.lon) < 0.3 for s in seen):
                    continue
                seen.append(r)
            keep.append(pd.DataFrame(seen))
        else:
            keep.append(g)
    df = pd.concat(keep, ignore_index=True)
    df['cell'] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(df.lat, df.lon)]
    return df


def buildings(raw: Path) -> pd.DataFrame:
    """Здания: тип, этажность, площадь застройки (габарит × 0,65) и общая площадь, м²."""
    with gzip.open(raw / 'osm_buildings.csv.gz', 'rt') as f:
        b = pd.read_csv(f).rename(columns={'@id': 'id', '@lat': 'lat', '@lon': 'lon', 'building:levels': 'levels'})
    with gzip.open(raw / 'osm_buildings_bbox.csv.gz', 'rt') as f:
        bb = pd.read_csv(io.StringIO(f.read()))
    b = b.merge(bb, on='id', how='left')
    h = (b.maxlat - b.minlat) * 111_320
    w = (b.maxlon - b.minlon) * 111_320 * np.cos(np.radians(b.lat))
    b['footprint'] = (h * w * 0.65).clip(10, 20_000)
    lv = pd.to_numeric(b['levels'], errors='coerce')
    default = b.building.map(DEFAULT_LEVELS)
    # тип 'yes' (тип не указан): большое пятно — скорее многоэтажка, маленькое — частный дом
    default = default.fillna(pd.Series(np.where(b.footprint >= 400, 5, 1), index=b.index))
    b['levels_used'] = lv.where(lv.between(1, 40)).fillna(default)
    b['floor_area'] = b.footprint * b.levels_used
    b['cell'] = [h3.latlng_to_cell(a, c, RES) for a, c in zip(b.lat, b.lon)]
    return b


# ---------------------------------------------------------------- сборка зон
def build_zones(raw: Path) -> tuple[pd.DataFrame, dict]:
    stats = pd.read_csv(raw / 'districts_stats.csv')
    polys = district_polygons(raw)

    rows = []
    for _, d in stats.iterrows():
        for c in _cells(polys[d.osm_id]):
            rows.append((c, d.district, d.district_en))
    z = pd.DataFrame(rows, columns=['zone', 'district', 'district_en']).drop_duplicates('zone').set_index('zone')
    z['lat'] = [h3.cell_to_latlng(c)[0] for c in z.index]
    z['lon'] = [h3.cell_to_latlng(c)[1] for c in z.index]
    z['area_km2'] = [h3.cell_area(c, 'km^2') for c in z.index]

    p = pois(raw)
    counts = p[p.cell.isin(z.index)].pivot_table(index='cell', columns='cat', values='osm_id', aggfunc='count')
    cats = ['metro', 'rail', 'airport', 'bus_stop', 'bus_station', 'office', 'shop', 'mall', 'market', 'food', 'night',
            'edu', 'school', 'health', 'hotel', 'park', 'culture', 'sport', 'industrial', 'commercial_area']
    for c in cats:
        z[f'n_{c}'] = counts.get(c, pd.Series(dtype=float)).reindex(z.index).fillna(0).astype(int)

    b = buildings(raw)
    b = b[b.cell.isin(z.index)]
    res = b[b.building.isin(RESIDENTIAL)]
    z['res_floor_m2'] = res.groupby('cell').floor_area.sum().reindex(z.index).fillna(0)
    z['n_res_buildings'] = res.groupby('cell').size().reindex(z.index).fillna(0).astype(int)
    # частный дом: помечен как house/detached, либо тип не указан, но пятно маленькое и этажей ≤ 2
    private = res.building.isin(PRIVATE) | ((res.footprint < 300) & (res.levels_used <= 2))
    z['n_private_houses'] = res[private].groupby('cell').size().reindex(z.index).fillna(0).astype(int)
    # доля частного сектора = доля жилой площади в частных домах (по числу зданий завышена сараями и гаражами)
    priv_floor = res[private].groupby('cell').floor_area.sum().reindex(z.index).fillna(0)
    z['private_share'] = (priv_floor / z.res_floor_m2.replace(0, np.nan)).fillna(0)
    z['commercial_floor_m2'] = b[b.building.isin(COMMERCIAL)].groupby('cell').floor_area.sum().reindex(z.index).fillna(0)

    # население района -> зоны пропорционально жилой площади
    dist_floor = z.groupby('district').res_floor_m2.transform('sum')
    dist_pop = z.district.map(stats.set_index('district').population_2019)
    z['population'] = (dist_pop * z.res_floor_m2 / dist_floor).round()
    z['wage'] = z.district.map(stats.set_index('district').wage_kzt_q3_2024)

    z['dist_center_km'] = km(z.lat, z.lon, *CENTER)
    metro = p[p.cat == 'metro']
    z['dist_metro_km'] = [float(km(a, o, metro.lat.values, metro.lon.values).min()) for a, o in zip(z.lat, z.lon)]
    z['dist_airport_km'] = km(z.lat, z.lon, *AIRPORT)

    geo = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {'district': d.district},
         'geometry': mapping(polys[d.osm_id])} for _, d in stats.iterrows()]}
    return z.sort_index(), geo


def zone_polygon(cell: str) -> list[tuple[float, float]]:
    """Вершины шестиугольника (lon, lat) для рисования карт."""
    return [(lon, lat) for lat, lon in h3.cell_to_boundary(cell)]


def nearest_zones(z: pd.DataFrame, lat: float, lon: float, k: int = 1) -> list[str]:
    d = km(z.lat.values, z.lon.values, lat, lon)
    return list(z.index[np.argsort(d)[:k]])


def zones_near_line(z: pd.DataFrame, line: LineString, max_km: float) -> list[str]:
    """Зоны, центр которых ближе max_km к линии (координаты линии: lon, lat)."""
    scale = math.cos(math.radians(43.25))
    pts = [Point(lon * scale * 111.32, lat * 111.32) for lat, lon in zip(z.lat, z.lon)]
    ln = LineString([(x * scale * 111.32, y * 111.32) for x, y in line.coords])
    return [c for c, p in zip(z.index, pts) if ln.distance(p) <= max_km]
