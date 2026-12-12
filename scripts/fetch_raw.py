"""Скачивает открытое сырьё для Алматы в data/raw/ и пишет контрольные суммы.

Источники (все открытые):
  * OpenStreetMap через Overpass API (зеркало maps.mail.ru; ODbL): границы 8 районов,
    объекты инфраструктуры, здания;
  * Open-Meteo Archive API (CC BY 4.0): погода по часам, Алматы;
  * статистика по районам (зарплата, население) переписана руками в data/raw/districts_stats.csv
    из источников, указанных в самом файле, этот скрипт её не скачивает.

Запуск из корня репозитория:  python scripts/fetch_raw.py
Повторный запуск перезаписывает файлы; OSM меняется каждый день, поэтому версия, на которой
посчитаны все числа, сохранена в git (data/raw/*.json, *.csv.gz) вместе с checksums.md5.
"""
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / 'data' / 'raw'
OVERPASS = 'https://maps.mail.ru/osm/tools/overpass/api/interpreter'
UA = {'User-Agent': 'ml2-course-project/1.0'}

# OSM-relation города Алматы и 8 его районов (admin_level 6)
CITY_AREA = 3602465058  # 3600000000 + id relation 2465058
DISTRICTS = [3072001, 3072130, 3072216, 3072217, 3072807, 3072808, 3390291, 5460063]

START, END = '2024-01-01', '2026-11-30'
LAT, LON = 43.238, 76.889  # центр Алматы (площадь Республики)


def overpass(query: str, timeout=300) -> bytes:
    data = urllib.parse.urlencode({'data': query}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(OVERPASS, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # сервер иногда отвечает 429/504
            print('  повтор после ошибки:', e)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError('Overpass не ответил')


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    print('районы: границы')
    ids = ','.join(map(str, DISTRICTS))
    (RAW / 'osm_districts.json').write_bytes(overpass(f'[out:json][timeout:200];rel(id:{ids});out geom;'))

    print('инфраструктура: точки и центры объектов')
    q = f"""[out:json][timeout:280];area({CITY_AREA})->.a;
(
  nwr(area.a)["amenity"~"^(university|college|school|kindergarten|hospital|clinic|restaurant|cafe|fast_food|bar|pub|nightclub|cinema|theatre|marketplace|bus_station)$"];
  nwr(area.a)["office"];
  nwr(area.a)["shop"];
  nwr(area.a)["railway"~"^(station|halt)$"];
  nwr(area.a)["station"="subway"];
  nwr(area.a)["highway"="bus_stop"];
  nwr(area.a)["aeroway"~"^(aerodrome|terminal)$"];
  nwr(area.a)["leisure"~"^(park|stadium|sports_centre)$"];
  nwr(area.a)["tourism"~"^(attraction|hotel|museum)$"];
  nwr(area.a)["landuse"~"^(industrial|commercial|retail)$"];
);
out center tags;"""
    (RAW / 'osm_pois.json').write_bytes(overpass(q))

    print('здания: центр, тип, этажность (CSV, ~180 тыс.)')
    q = f"""[out:csv(::id,::lat,::lon,building,"building:levels";true;",")][timeout:280];
area({CITY_AREA})->.a;way(area.a)["building"];out center;"""
    with gzip.open(RAW / 'osm_buildings.csv.gz', 'wb') as f:
        f.write(overpass(q))

    print('здания: габаритные прямоугольники (для оценки площади застройки)')
    bb = json.loads(overpass(f'[out:json][timeout:280];area({CITY_AREA})->.a;way(area.a)["building"];out ids bb;'))
    rows = ['id,minlat,minlon,maxlat,maxlon'] + [
        f"{e['id']},{e['bounds']['minlat']},{e['bounds']['minlon']},{e['bounds']['maxlat']},{e['bounds']['maxlon']}"
        for e in bb['elements'] if 'bounds' in e]
    with gzip.open(RAW / 'osm_buildings_bbox.csv.gz', 'wt') as f:
        f.write('\n'.join(rows) + '\n')

    print('проспект Райымбека (коридор автобусной полосы, Stage 4)')
    q = f"""[out:json][timeout:200];area({CITY_AREA})->.a;
way(area.a)["highway"~"^(primary|secondary|trunk)$"]["name"~"Райымбек"];out geom;"""
    (RAW / 'osm_corridor_raiymbek.json').write_bytes(overpass(q))

    print('погода по часам: Open-Meteo')
    params = urllib.parse.urlencode({
        'latitude': LAT, 'longitude': LON, 'start_date': START, 'end_date': END, 'timezone': 'Asia/Almaty',
        'hourly': 'temperature_2m,precipitation,snowfall,snow_depth',
        'daily': 'temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,snowfall_sum',
    })
    req = urllib.request.Request(f'https://archive-api.open-meteo.com/v1/archive?{params}', headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        (RAW / 'weather_almaty.json').write_bytes(r.read())

    lines = []
    for p in sorted(RAW.iterdir()):
        if p.name != 'checksums.md5':
            lines.append(f'{hashlib.md5(p.read_bytes()).hexdigest()}  {p.name}  {p.stat().st_size} bytes')
    (RAW / 'checksums.md5').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    meta = json.loads((RAW / 'osm_pois.json').read_text())['osm3s']
    print('снимок OSM:', meta.get('timestamp_osm_base'))


if __name__ == '__main__':
    main()
