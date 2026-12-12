"""Собирает presentation/slides.html и presentation/slides.pdf (16:9) из results/*.json и docs/figures/.

Запуск из корня репозитория:  python presentation/build_slides.py   (для PDF нужен Google Chrome)
"""
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'presentation'
FIG = ROOT / 'docs' / 'figures'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
S1, S2, S3, S4 = (json.loads((ROOT / f'results/stage{i}.json').read_text()) for i in range(1, 5))


def n(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',').replace('-', '−')


def pct(x, d=0):
    return n(100 * x, d) + '%'


def img(name, h=None, w=None):
    data = base64.b64encode((FIG / f'{name}.png').read_bytes()).decode()
    style = (f'max-height:{h}in;' if h else '') + (f'max-width:{w};' if w else 'max-width:100%;')
    return f'<img src="data:image/png;base64,{data}" style="{style}">'


exp = S1['thesis_experiment']
sens = {r['delta_h']: r for r in S1['thesis_sensitivity_delta']}
crit = {r['k']: r for r in S1['criteria']}
fair = S3['fairness']
wg = S3['wape_by_group']
det = {r['m']: r for r in S4['detection']}
inter = {(r['зарплата'], r['жильё']): r for r in S3['intersectional']}
mit = S3['mitigation']

slides = []


def slide(title, body, kicker=''):
    k = f'<div class="kicker">{kicker}</div>' if kicker else ''
    slides.append(f'<section>{k}<h2>{title}</h2>{body}</section>')


# 1. титул
slides.append(f"""<section class="title"><div class="kicker">ML II · RK2 · Project 1 · Urban Mobility</div>
<h1>The Hidden Districts<br>of Almaty</h1>
<p class="lead">Сколько в Алматы «типов мобильности», если районы никто не размечал — и что их определяет:
застройка или люди?</p>
<div class="thesis">Тезис: <b>кластеры городского поведения отражают инфраструктуру, а не людей</b></div>
<p class="muted">Marua Makpyr · декабрь 2026 · github.com/marua-git/hidden-districts-almaty</p></section>""")

# 2. ответ
slide('Главное за одну минуту', f"""<div class="grid4">
<div class="stat"><div class="big">3</div><div>типа зон: спальные, деловые, вечерние. Устойчивы (ARI {n(S1['ari_bootstrap']['mean'], 2)}), но это ветви одного облака</div></div>
<div class="stat"><div class="big">{pct(exp['инфраструктура']['mean'])} vs {pct(exp['люди']['mean'])}</div><div>зон меняют тип, если переставить инфраструктуру vs людей. Тезис верен — пока разница во времени выезда &lt; 2 ч</div></div>
<div class="stat"><div class="big">×{n(fair['wape_ratio_low_high']['медиана'], 2)}</div><div>ошибка прогноза в районах с низкой зарплатой. У идеального прогноза ×{n(fair['oracle_wape_ratio']['медиана'], 2)}: виноваты данные, не модель</div></div>
<div class="stat"><div class="big">0 / {pct(det[0.5]['тревога, калибр. PSI'])}</div><div>тревог дрейфа при сильной полосе: учебный порог PSI 0,1 / калиброванный</div></div>
</div>
<p class="note">Город настоящий (OSM, статистика районов, погода, праздники). Поездки синтетические — открытых нет. Поэтому тезис проверен
<b>экспериментом</b> в симуляторе, а не только корреляцией.</p>""", 'Ответ')

# 3. данные
slide('Данные: настоящий город, синтетические поездки', f"""<div class="two">
<div><table>
<tr><th>что</th><th>источник</th><th></th></tr>
<tr><td>8 районов, 800 зон H3 (~0,88 км²)</td><td>OpenStreetMap</td><td class="ok">настоящее</td></tr>
<tr><td>10 066 объектов, 183 629 зданий</td><td>OpenStreetMap</td><td class="ok">настоящее</td></tr>
<tr><td>зарплата районов Q3 2024: 307–563 тыс. ₸</td><td>TALDAU / NUR.KZ</td><td class="ok">настоящее</td></tr>
<tr><td>население районов 2019</td><td>Википедия</td><td class="ok">настоящее</td></tr>
<tr><td>погода по часам, праздники РК</td><td>Open-Meteo, holidays</td><td class="ok">настоящее</td></tr>
<tr><td>выезды на такси по часам, 2024–2026</td><td>симулятор hd/simulate.py</td><td class="warn">синтетика</td></tr>
</table>
<p class="small">Спрос зоны = сумма 10 поводов (дом, работа, учёба, магазины, еда, ночь, аэропорт, вокзал, метро, досуг).
«Масса» повода — из OSM, форма дня — шаблон. Люди: γ = 1 (богаче — чаще такси), δ = 0,75 ч (беднее — раньше утром).</p></div>
<div>{img('s0_03_maps_volume_wage', h=4.6)}</div></div>""", 'Данные')

# 4. сколько типов
slide('Сколько типов: k = 3 — устойчивее всего и дальше всего от шума', f"""{img('s1_04_choose_k', h=2.6)}
<div class="two"><ul>
<li>Silhouette {n(crit[3]['silhouette'], 3)} против {n(crit[3]['silhouette_null'], 3)} у облака без групп</li>
<li>ARI на 20 bootstrap {n(crit[3]['ari_boot'], 3)} против {n(crit[3]['ari_boot_null'], 3)}</li>
<li>DB и CH лучше при k = 8, BIC — при k = 5, но k ≥ 4 неустойчивы</li></ul>
<ul><li>K-Means и GMM: ARI {n(S1['ari_kmeans_gmm'], 2)} — границы мягкие</li>
<li>DBSCAN: {S1['dbscan']['n_clusters']} группы и {pct(S1['dbscan']['noise_share'])} шума</li>
<li>Trustworthiness: PCA 3D {n(S1['trustworthiness']['PCA 3D'], 3)}, UMAP {n(S1['trustworthiness']['UMAP 2D'], 3)}</li></ul></div>""", 'Stage 1')

# 5. три типа
slide('Три типа зон Алматы', f"""{img('s1_05_types_profiles_map', h=4.3)}
<div class="grid3"><div><b class="c0">Спальные · {S1['type_sizes']['спальные']}</b><br>пик в 8:00, 84% выездов из дома, окраины и частный сектор</div>
<div><b class="c1">Вечерние · {S1['type_sizes']['вечерние (кафе и бары)']}</b><br>пик в 19:00 и ночь, кафе 21% и бары 9%: центр, предгорья, аэропорт</div>
<div><b class="c2">Деловые · {S1['type_sizes']['деловые']}</b><br>пик в 18:00, работа 36%: офисы, промзоны севера, вузы</div></div>""", 'Stage 1')

# 6. ловушка
tr = S1['traps']
slide('Ловушка: высокий silhouette ничего не доказывает', f"""<div class="two"><div>
<table><tr><th>что кластеризуем</th><th>silhouette</th></tr>
<tr><td>только объём (log выездов)</td><td><b>{n(tr['только объём (log выездов)']['mean'], 2)}</b></td></tr>
<tr><td>форма дня (настоящие типы)</td><td>{n(tr['данные (форма дня)']['mean'], 2)}</td></tr>
<tr><td>гауссово облако без групп</td><td>{n(tr['нулевое облако']['mean'], 2)}</td></tr>
<tr><td>перемешанные часы</td><td>{n(tr['перемешанные часы']['mean'], 2)}</td></tr></table>
<p>«Большие и маленькие зоны» дают самый красивый silhouette — и самый бесполезный ответ. Облако, где групп нет по
построению, даёт 0,29. Доказательство — <b>запас над нулевой моделью и устойчивость</b>, а не число само по себе.</p></div>
<div>{img('s1_06_embeddings', h=2.2)}<p class="small">UMAP и t-SNE показывают ветви, а не острова; расстояния между ветвями
на этих картинках не интерпретирую.</p></div></div>""", 'Stage 1 · trap')

# 7. тезис
slide('Тезис: эксперимент, который возможен только в симуляторе', f"""<div class="two"><div>
<table><tr><th>что переставили</th><th>сменили тип</th></tr>
<tr><td>инфраструктуру между зонами</td><td><b>{pct(exp['инфраструктура']['mean'])}</b> ± {pct(exp['инфраструктура']['std'])}</td></tr>
<tr><td>людей (зарплаты районов)</td><td>{pct(exp['люди']['mean'])} ± {pct(exp['люди']['std'])}</td></tr>
<tr><td>ничего (новый шум)</td><td>{pct(exp['ничего (новый шум)']['mean'], 1)}</td></tr></table>
<p>Корреляция: тип угадывается по инфраструктуре ({n(S1['thesis_predictive']['инфраструктура']['balanced_accuracy']['mean'], 2)})
лучше, чем по людям ({n(S1['thesis_predictive']['люди']['balanced_accuracy']['mean'], 2)}), но в городе они связаны.</p>
<p><b>Где тезис ломается:</b> если в бедных районах выезжают раньше на ≥ 2,25 ч, тип меняют {pct(sens[2.25]['смена_типа_люди'])} зон
и типы совпадают с группами зарплаты (ARI {n(sens[2.25]['ARI_типы_vs_группа_зарплаты'], 2)}). Это проверяемо на данных Onay.</p></div>
<div>{img('s1_08_thesis_experiment', h=3.9)}</div></div>""", 'Stage 1 · тезис')

# 8. VAE
slide('VAE: модель сама нашла будни, субботы и праздники', f"""<div class="two"><div>{img('s2_03_vae_latent', h=3.3)}</div>
<div>{img('s2_02_beta_sweep', h=2.0)}<ul class="small">
<li>День = 24 ч × 3 типа, нормирован на «типичный час» за 28 дней</li>
<li>β ↑ → KL {n(S2['vae_beta_sweep'][0]['kl'], 1)} → {n(S2['vae_beta_sweep'][-1]['kl'], 1)}, восстановление хуже при β ≥ 2; выбран β = 0,5</li>
<li>Снежные дни — внутри будней; два 1 января — далеко в стороне</li></ul></div></div>""", 'Stage 2')

# 9. GAN
slide('Условный WGAN-GP рисует редкие дни — кроме Нового года', f"""<div class="two twoL"><div>{img('s2_06_generated_rare_days', h=5.4)}</div>
<div><table><tr><th>проверка</th><th>результат</th></tr>
<tr><td>mode collapse</td><td>5 из 6 режимов на всех seed; пропущен один день — 1 января</td></tr>
<tr><td>MMD к тесту</td><td>cGAN {n(S2['mmd']['cGAN']['mean'], 4)}, VAE {n(S2['mmd']['VAE']['mean'], 4)}, реальный год ≈ 0</td></tr>
<tr><td>TSTR, ROC-AUC</td><td>{n(S2['tstr']['TSTR']['mean'], 2)} против {n(S2['tstr']['TRTR']['mean'], 2)} на реальных; Δ {n(S2['tstr_delta_ci']['TSTR']['медиана'], 2)} [{n(S2['tstr_delta_ci']['TSTR']['2.5%'], 2)}; {n(S2['tstr_delta_ci']['TSTR']['97.5%'], 2)}]</td></tr>
<tr><td>приватность (DCR)</td><td>{pct(S2['privacy']['share_closer_than_p5']['mean'])} синтетики ближе 5-го перцентиля (ожид. 5%)</td></tr></table>
<p class="small"><b>Генератор не рисует то, чего нет в условии:</b> «праздник» есть, «1 января» нет. Синтетика не помогла
распознавать редкие дни: пользы не видно, вред не доказан (27 редких дней в тесте).</p></div></div>""", 'Stage 2')

# 10. справедливость
slide('Хуже ли прогноз в бедных районах? Да — но из-за данных', f"""{img('s3_01_wape_by_group', h=3.0)}
<div class="two"><ul>
<li>WAPE: низкая {n(wg['низкая']['model']['mean'], 3)}, высокая {n(wg['высокая']['model']['mean'], 3)} → <b>×{n(fair['wape_ratio_low_high']['медиана'], 3)}</b> [{n(fair['wape_ratio_low_high']['2.5%'], 3)}; {n(fair['wape_ratio_low_high']['97.5%'], 3)}]</li>
<li>Идеальный прогноз: ×{n(fair['oracle_wape_ratio']['медиана'], 3)} — разрыв почти неустраним</li>
<li>Разница смещения: {n(fair['bias_diff_low_high']['медиана'], 3)} [{n(fair['bias_diff_low_high']['2.5%'], 3)}; {n(fair['bias_diff_low_high']['97.5%'], 3)}]</li></ul>
<ul><li><b>Худшие — частный сектор в богатых районах:</b> WAPE {n(inter[('высокая', 'частный сектор')]['WAPE'], 2)} (дачи и предгорья)</li>
<li>Прокси: зарплату угадывают по координатам, AUC {n(S3['proxy']['auc']['mean'], 2)} — убрать столбец ≠ убрать признак</li></ul></div>""", 'Stage 3')

# 11. митигация + model card
slide('Митигация: цена справедливости — точность', f"""<div class="two"><div>{img('s3_02_mitigation_curve', h=3.9)}</div>
<div><ul><li>Перевзвешивание, w = {mit['w_star']} выбран <b>на валидации</b>: разрыв {n(mit['test_ratio_before']['mean'], 3)} → {n(mit['test_ratio_after']['mean'], 3)},
WAPE {n(mit['test_wape_before']['mean'], 3)} → {n(mit['test_wape_after']['mean'], 3)}</li>
<li>Пост-обработка: разрыв смещения {n(mit['base_bias_diff']['mean'], 3)} → {n(mit['postproc_bias_diff']['mean'], 3)}</li>
<li>Модель уже ближе к равенству, чем идеальный прогноз; дальше — только за счёт богатых зон</li>
<li><b>Лечение — в данных:</b> Onay, GPS автобусов, подсчёты на окраинах</li></ul>
<p class="small"><b>Model Card:</b> учебная модель, не для решений о людях и ценах; отчёт только по группам; прогноз с интервалом
для каждой зоны. Подпишу — как учебную, с ограничениями.</p></div></div>""", 'Stage 3')

# 12. MLOps и дрейф
slide('Сервис и дрейф: автобусная полоса на проспекте Райымбека', f"""<div class="two twoL"><div>{img('s4_03_psi_ks', h=2.9)}
<table><tr><th>m (ушло в автобус)</th><th>PSI</th><th>порог 0,1</th><th>калибр. {n(S4['psi_threshold_calibrated'], 4)}</th><th>сменили тип</th></tr>
{''.join(f"<tr><td>{pct(m)}</td><td>{n(r['PSI первые 8 недель (медиана)'], 4)}</td><td>{pct(r['тревога, учебный порог 0,1'])}</td><td>{pct(r['тревога, калибр. PSI'])}</td><td>{'—' if m == 0 else pct(S4['api_type_switch_share'][str(m)])}</td></tr>" for m, r in det.items())}
</table></div>
<div><div class="pipe">FastAPI /predict, /health · Pydantic → Docker · HEALTHCHECK → pytest (24) → GitHub Actions: ruff · test · build · smoke → MLflow run zone_type_v1 → откат через MODEL_PATH</div>
<ul class="small"><li>Учебный порог PSI 0,1 молчит всегда; калибровать на обычной изменчивости</li>
<li>KS p &lt; 0,05 в {pct(S4['ks_p_significant_share_pre'])} окон без полосы: большая выборка — смотреть на размер эффекта</li>
<li>Полоса — дрейф данных (смена типа — правильный ответ); для прогноза — и дрейф концепции на неделю</li></ul></div></div>""", 'Stage 4')

# 13. кейс и 2030
slide('Street Bump и мой проект в 2030', """<div class="two"><div><h3>Boston Street Bump (2011–2012)</h3>
<p>Ямы «находили» смартфоны водителей — больше в богатых районах. Город прогнал приложение на служебных машинах.</p>
<p><b>У меня то же:</b> где меньше поездок, там больше ошибка; OSM беднее на окраинах; такси ≠ мобильность.
Перевзвешивание почти не помогло — помогает сбор данных там, где их мало.</p></div>
<div><h3>2030</h3><ul>
<li><b>Foundation models:</b> эмбеддинги местности из спутника вместо OSM — но заново аудит для окраин</li>
<li><b>Регулирование:</b> AI Act, закон РК о персональных данных — Model Card и групповые отчёты обязательны</li>
<li><b>Edge AI:</b> валидатор считает поток и шлёт только «зона × час» — данные там, где нет такси</li>
<li><b>Объяснимость:</b> тип = график дня; прогноз — с интервалом и причинами</li></ul></div></div>""", 'Stage 5')

# 14. ограничения
slide('Слабые места — называю сама', """<ol class="big-list">
<li><b>Поездки синтетические.</b> Симулятор сам задаёт механизм; эксперимент показывает, <i>при каком</i> влиянии людей тезис ломается, но не доказывает его для настоящего Алматы.</li>
<li><b>Зарплата — одна цифра на район</b> (8 значений), население 2019 года. Худшая подгруппа прячется внутри «богатых» районов.</li>
<li><b>OSM неполон:</b> у 63% зданий тип не указан, этажность — у 8%.</li>
<li><b>Такси ≠ мобильность:</b> автобус, метро и пешие поездки не моделируются.</li>
<li><b>Мало редких дней</b> (27 в тесте) — широкие интервалы в Stage 2.</li></ol>
<p class="note">Что дальше: валидации Onay по остановкам и часам — проверить условие «разница во времени выезда &lt; 2 ч» на настоящих данных.</p>""", 'Итог')

css = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Helvetica Neue', Arial, sans-serif; color: #1d1d1f; background: #ffffff; }
section { width: 13.333in; height: 7.5in; padding: 0.45in 0.6in; position: relative; break-after: page; overflow: hidden; }
section::after { content: ''; position: absolute; left: 0; top: 0; width: 0.12in; height: 100%; background: linear-gradient(#1b9e77, #7570b3, #d95f02); }
h1 { font-size: 46pt; margin: 0.3in 0 0.2in; line-height: 1.05; }
h2 { font-size: 25pt; margin: 0 0 0.18in; }
h3 { font-size: 15pt; margin: 0 0 6pt; }
.kicker { font-size: 11pt; letter-spacing: .08em; text-transform: uppercase; color: #7570b3; font-weight: 700; margin-bottom: 4pt; }
.lead { font-size: 18pt; max-width: 9.5in; color: #333; }
.thesis { font-size: 19pt; margin: 0.35in 0; padding: 14pt 18pt; background: #f4f2fb; border-left: 5px solid #7570b3; max-width: 10.5in; }
.muted { color: #777; font-size: 12pt; position: absolute; bottom: 0.45in; }
p, li, td, th { font-size: 13.5pt; line-height: 1.35; }
.small, .small li, .small td { font-size: 11.5pt; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 0.35in; align-items: start; }
.twoL { grid-template-columns: 1.55fr 1fr; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.25in; margin-top: 8pt; font-size: 12.5pt; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.22in; margin-top: 0.15in; }
.stat { background: #f6f6f8; border-radius: 10px; padding: 14pt; font-size: 12.5pt; line-height: 1.35; }
.big { font-size: 30pt; font-weight: 800; color: #7570b3; margin-bottom: 6pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 8pt; }
th, td { border-bottom: 1px solid #ddd; padding: 4pt 6pt; text-align: left; font-size: 12pt; }
th { color: #555; font-weight: 600; }
.ok { color: #1b9e77; font-weight: 700; } .warn { color: #d95f02; font-weight: 700; }
.c0 { color: #1b9e77; } .c1 { color: #7570b3; } .c2 { color: #d95f02; }
.note { margin-top: 0.25in; padding: 10pt 14pt; background: #fff6ed; border-left: 4px solid #d95f02; font-size: 13pt; }
.pipe { background: #f4f2fb; padding: 10pt 12pt; border-radius: 8px; font-size: 12pt; margin-bottom: 8pt; }
img { display: block; margin: 0 auto; }
ul, ol { margin: 4pt 0 0 0; padding-left: 20pt; }
.big-list li { font-size: 15pt; margin-bottom: 8pt; }
"""
html = f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Hidden Districts of Almaty</title><style>{css}</style></head><body>{"".join(slides)}</body></html>'
(OUT / 'slides.html').write_text(html)
subprocess.run([CHROME, '--headless', '--disable-gpu', f'--print-to-pdf={OUT / "slides.pdf"}', '--no-pdf-header-footer',
                (OUT / 'slides.html').as_uri()], check=True, capture_output=True)
print('ok:', OUT / 'slides.pdf', '| слайдов:', len(slides))
