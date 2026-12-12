"""API: профиль зоны (выезды по часам будней и выходных) -> тип мобильности.

Модель обучена в notebooks/01_clusters.ipynb: доли по часам -> PCA(3) -> K-Means(3).
Какая версия модели используется, задаёт переменная окружения MODEL_PATH (на ней держится откат).
"""
import math
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv('MODEL_PATH', Path(__file__).resolve().parent.parent / 'models' / 'zone_type_v1.joblib'))
bundle = joblib.load(MODEL_PATH)
MODEL_VERSION = MODEL_PATH.stem
NAMES = {int(k): v for k, v in bundle['names'].items()}

app = FastAPI(title='Hidden Districts of Almaty: zone mobility type', version=MODEL_VERSION)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # стандартный ответ 422 повторяет вход, а inf/NaN не сериализуются в JSON: возвращаю только место и причину
    detail = [{'loc': list(e.get('loc', [])), 'msg': e.get('msg', ''), 'type': e.get('type', '')} for e in exc.errors()]
    return JSONResponse(status_code=422, content={'detail': detail})


class ZoneProfile(BaseModel):
    weekday: list[float] = Field(..., description='24 числа: выезды из зоны в каждый час будней (0–23), сумма или среднее')
    weekend: list[float] = Field(..., description='24 числа: то же для выходных и праздников')

    @field_validator('weekday', 'weekend')
    @classmethod
    def check_hours(cls, v):
        if len(v) != 24:
            raise ValueError('нужно ровно 24 значения, по одному на час')
        if any(not math.isfinite(x) or x < 0 for x in v):
            raise ValueError('значения должны быть конечными (не NaN и не бесконечность) и неотрицательными')
        if sum(v) <= 0:
            raise ValueError('в профиле нет ни одного выезда')
        return v


# Примеры для /docs: типичная зона каждого типа (ближайшая к центру типа в ноутбуке 01),
# сколько из каждых 1000 выездов будней (выходных) приходится на каждый час. Масштаб не важен: API смотрит только на форму дня.
EXAMPLES = {
    'spalnye': {
        'summary': 'Спальная зона (Турксибский район)',
        'description': 'утренний пик в 8: отсюда уезжают на работу; ожидаемый ответ — «спальные»',
        'value': {'weekday': [10, 6, 4, 4, 4, 9, 45, 135, 143, 72, 36, 37, 45, 46, 41, 39, 35, 43, 55, 56, 47, 41, 30, 17],
                  'weekend': [17, 10, 7, 5, 6, 6, 13, 23, 40, 57, 73, 85, 86, 82, 76, 70, 64, 60, 58, 51, 37, 35, 22, 18]},
    },
    'delovye': {
        'summary': 'Деловая зона (Жетысуский район)',
        'description': 'вечерний пик в 18: отсюда уезжают с работы; ожидаемый ответ — «деловые»',
        'value': {'weekday': [11, 7, 6, 5, 4, 6, 23, 53, 52, 36, 31, 35, 48, 58, 51, 41, 49, 101, 134, 105, 61, 38, 26, 19],
                  'weekend': [22, 17, 13, 9, 6, 4, 8, 13, 21, 32, 49, 61, 83, 89, 90, 87, 84, 76, 61, 51, 41, 34, 27, 22]},
    },
    'vechernie': {
        'summary': 'Вечерняя зона (Жетысуский район)',
        'description': 'пик в 19 и ночной хвост: кафе и бары; ожидаемый ответ — «вечерние (кафе и бары)»',
        'value': {'weekday': [31, 19, 15, 10, 6, 6, 24, 56, 53, 30, 25, 35, 44, 49, 49, 38, 39, 57, 77, 83, 77, 67, 59, 50],
                  'weekend': [66, 47, 36, 22, 12, 3, 4, 9, 13, 21, 32, 39, 55, 62, 68, 70, 62, 63, 58, 52, 46, 55, 52, 51]},
    },
    'oshibka': {
        'summary': 'Неверный вход: 23 числа и отрицательное значение → 422',
        'description': 'проверка Pydantic: ровно 24 числа, конечные, неотрицательные',
        'value': {'weekday': [1] * 22 + [-5], 'weekend': [1] * 24},
    },
}

class Prediction(BaseModel):
    type_id: int
    type_name: str
    scores: dict[str, float]
    model_version: str
    note: str = 'тип описывает форму дня зоны, а не людей, которые в ней живут'


def to_shares(p: ZoneProfile) -> np.ndarray:
    wd, we = np.array(p.weekday, dtype=float), np.array(p.weekend, dtype=float)
    return np.concatenate([wd / wd.sum(), we / we.sum()])[None, :]


@app.get('/health')
def health():
    return {'status': 'ok', 'model_version': MODEL_VERSION, 'n_types': len(NAMES), 'types': NAMES}


@app.post('/predict', response_model=Prediction)
def predict(profile: ZoneProfile = Body(..., openapi_examples=EXAMPLES)):
    z = bundle['pca'].transform(to_shares(profile))[:, :bundle['n_components']]
    dist = bundle['kmeans'].transform(z)[0]
    # мягкая оценка близости к каждому типу: exp(−d² / 2·медиана²), нормированная на 1
    w = np.exp(-(dist ** 2) / (2 * np.median(dist) ** 2))
    w = w / w.sum()
    raw = int(np.argmin(dist))
    k = int(bundle['remap'][raw])
    scores = {NAMES[int(bundle['remap'][i])]: round(float(w[i]), 4) for i in range(len(w))}
    return Prediction(type_id=k, type_name=NAMES[k], scores=scores, model_version=MODEL_VERSION)
