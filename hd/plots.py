"""Общий стиль графиков и карта зон."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from .zones import zone_polygon

FIG = Path(__file__).resolve().parent.parent / 'docs' / 'figures'

# цвета типов зон (одни и те же во всех ноутбуках, отчёте и презентации)
TYPE_COLORS = ['#1b9e77', '#7570b3', '#d95f02', '#e7298a', '#66a61e', '#a6761d']
GREY = '#bdbdbd'
SHORT = {'Алатауский': 'Алатау', 'Алмалинский': 'Алмалы', 'Ауэзовский': 'Ауэзов', 'Бостандыкский': 'Бостандык',
         'Жетысуский': 'Жетысу', 'Медеуский': 'Медеу', 'Наурызбайский': 'Наурызбай', 'Турксибский': 'Турксиб'}


def style():
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
        'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'legend.frameon': False,
    })


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png')


def draw_districts(ax, districts_geo: dict, lw=0.8, color='#555555', labels=True):
    for f in districts_geo['features']:
        g = f['geometry']
        polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for poly in polys:
            x, y = np.array(poly[0]).T
            ax.plot(x, y, color=color, lw=lw, zorder=3)
        if labels:
            allx = np.concatenate([np.array(p[0])[:, 0] for p in polys])
            ally = np.concatenate([np.array(p[0])[:, 1] for p in polys])
            ax.text(np.median(allx), np.median(ally), SHORT.get(f['properties']['district'], f['properties']['district']),
                    fontsize=7, ha='center', color='#333333', zorder=4,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))


def zone_map(ax, cells, colors, districts_geo=None, title=None, background_cells=None):
    """Карта шестиугольников: cells — список H3, colors — цвет на каждый."""
    if background_cells is not None:
        ax.add_collection(PolyCollection([zone_polygon(c) for c in background_cells], facecolors='#eeeeee',
                                         edgecolors='white', linewidths=0.2))
    ax.add_collection(PolyCollection([zone_polygon(c) for c in cells], facecolors=colors, edgecolors='white', linewidths=0.2))
    if districts_geo is not None:
        draw_districts(ax, districts_geo)
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(43.25)))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
