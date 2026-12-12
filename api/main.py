"""API: профиль зоны (выезды по часам будней и выходных) -> тип мобильности.

Модель обучена в notebooks/01_clusters.ipynb: доли по часам -> PCA(3) -> K-Means(3).
Какая версия модели используется, задаёт переменная окружения MODEL_PATH (на ней держится откат).
"""
import math
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Request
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
def predict(profile: ZoneProfile):
    z = bundle['pca'].transform(to_shares(profile))[:, :bundle['n_components']]
    dist = bundle['kmeans'].transform(z)[0]
    # мягкая оценка близости к каждому типу: exp(−d² / 2·медиана²), нормированная на 1
    w = np.exp(-(dist ** 2) / (2 * np.median(dist) ** 2))
    w = w / w.sum()
    raw = int(np.argmin(dist))
    k = int(bundle['remap'][raw])
    scores = {NAMES[int(bundle['remap'][i])]: round(float(w[i]), 4) for i in range(len(w))}
    return Prediction(type_id=k, type_name=NAMES[k], scores=scores, model_version=MODEL_VERSION)
