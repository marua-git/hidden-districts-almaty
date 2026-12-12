import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import EXAMPLES, NAMES, app

client = TestClient(app)


def peak(*hours, width=1.2):
    h = np.arange(24)
    y = sum(np.exp(-0.5 * ((h - c) / width) ** 2) for c in hours)
    return list(y + 0.01)


WEEKEND = peak(14, width=3)


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert body['n_types'] == len(NAMES) == 3


def test_morning_peak_is_residential():
    # острый утренний пик выездов = отсюда уезжают на работу
    r = client.post('/predict', json={'weekday': peak(8), 'weekend': WEEKEND})
    assert r.status_code == 200
    assert r.json()['type_name'] == 'спальные'


def test_evening_peak_is_business():
    r = client.post('/predict', json={'weekday': peak(18), 'weekend': WEEKEND})
    assert r.json()['type_name'] == 'деловые'


def test_late_night_is_evening_type():
    # пик в 21–23 и ночной хвост — кафе и бары
    r = client.post('/predict', json={'weekday': peak(20, 23, width=2), 'weekend': peak(0, 22, width=2)})
    assert r.json()['type_name'].startswith('вечерние')


def test_scores_sum_to_one():
    r = client.post('/predict', json={'weekday': peak(8), 'weekend': WEEKEND}).json()
    assert abs(sum(r['scores'].values()) - 1) < 1e-3
    assert set(r['scores']) == set(NAMES.values())


def test_scale_does_not_matter():
    # API смотрит на форму дня: умножение всех чисел на константу не меняет ответ
    a = client.post('/predict', json={'weekday': peak(18), 'weekend': WEEKEND}).json()
    b = client.post('/predict', json={'weekday': [x * 50 for x in peak(18)], 'weekend': [x * 50 for x in WEEKEND]}).json()
    assert a['type_id'] == b['type_id']


@pytest.mark.parametrize('bad', [
    {'weekday': [1.0] * 23, 'weekend': [1.0] * 24},          # не 24 часа
    {'weekday': [-1.0] + [1.0] * 23, 'weekend': [1.0] * 24},  # отрицательное число
    {'weekday': [0.0] * 24, 'weekend': [1.0] * 24},          # ни одного выезда
    {'weekday': [1.0] * 24},                                 # нет выходных
    {'weekday': [float('inf')] + [1.0] * 23, 'weekend': [1.0] * 24},  # бесконечность
    {'weekday': [1.0] * 24, 'weekend': [float('nan')] + [1.0] * 23},  # NaN
    {'weekday': ['много'] + [1.0] * 23, 'weekend': [1.0] * 24},       # не число
])
def test_invalid_input_rejected(bad):
    # тело собираю сам: json.dumps пишет inf/nan как Infinity/NaN, httpx такие числа отправлять отказывается
    r = client.post('/predict', content=json.dumps(bad), headers={'content-type': 'application/json'})
    assert r.status_code == 422


def test_real_zones_match_notebook():
    # на реальных профилях из Stage 1 API должен давать те же типы, что ноутбук
    prof = pd.read_csv('results/zone_profiles.csv', index_col=0)
    types = pd.read_csv('results/zone_types.csv', index_col=0)
    for zone in prof.index[::10]:
        row = prof.loc[zone].values
        r = client.post('/predict', json={'weekday': list(row[:24]), 'weekend': list(row[24:])}).json()
        assert r['type_id'] == types.loc[zone, 'type']


@pytest.mark.parametrize('key, expected', [('spalnye', 'спальные'), ('delovye', 'деловые'), ('vechernie', 'вечерние')])
def test_docs_examples(key, expected):
    # примеры, которые видит пользователь в /docs, должны давать заявленный тип
    r = client.post('/predict', json=EXAMPLES[key]['value'])
    assert r.status_code == 200
    assert r.json()['type_name'].startswith(expected)


def test_docs_error_example_rejected():
    assert client.post('/predict', json=EXAMPLES['oshibka']['value']).status_code == 422
