"""
Standard country pack as one self-contained HTML page (tabs: damage, deaths, people affected), built on ``pack.py`` and ``country_series.py`` output.

Three warming cases instead of SSP names: lower (SSP1 climate), central (SSP2), higher (SSP5); population and income on the same middle-of-the-road
path in all three. The page embeds its pictures, so it is one file. It shows EM-DAT-derived recorded values: keep it private (licence).

Usage: ``pixi run python experiments/multi/html_pack.py ISO`` (needs ``pack.py ISO`` to have run: the driver split and the three series)
"""

import base64
import html
import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import country_series as cs
import pack

OUT = cs.OUT
NAMES = pack.NAMES
TAB = {"damage": "Damage", "deaths": "Deaths", "affected": "People affected"}
UNIT = {"damage": "billion 2025 US$ per year", "deaths": "people per year", "affected": "people per year"}
DRIVER_WORD = {
    "population": "population growth",
    "income": "income growth",
    "rain": "heavier rain",
    "cyclones": "cyclones",
}


def warming_chart(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.8), dpi=150)
    years = list(range(2024, cs.LAST + 1, 1))
    labels = cs.case_labels()
    for k in cs.SSPS:
        w = [cs.curves.climate_years.case_for(y, k)["warming"] for y in years]
        ax.plot(years, w, color=cs.CASE_COLOURS[k], lw=2.2, label=labels[k])
    ax.set_ylabel("global warming, °C above\npre-industrial", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def table_html(t: pl.DataFrame, series: str) -> str:
    cols = (2023, *cs.YEARS)
    f = lambda x: cs.fmt(x, series)  # noqa: E731
    head = "<tr><th>Exceeded once in</th><th>2023 (today)</th>" + "".join(f"<th>{y}</th>" for y in cs.YEARS) + "</tr>"
    rows = []
    for q, name in [(f"once_in_{n}", f"{n} years") for n in cs.LEVELS] + [("expected", "Expected per year")]:
        cells = []
        for y in cols:
            band = (
                f" <span class=band>({f(cs.get(t, q, y, 2, 'perdraw_lb'))}–{f(cs.get(t, q, y, 2, 'perdraw_ub'))})</span>"
                if q != "expected"
                else ""
            )
            main = f"<b>{f(cs.get(t, q, y, 2))}</b>{band}"
            if y != 2023:
                main += f"<br><span class=range>{f(cs.get(t, q, y, 1))} / {f(cs.get(t, q, y, 5))}</span>"
            cells.append(f"<td>{main}</td>")
        rows.append(f"<tr><th>{name}</th>{''.join(cells)}</tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def verdict(name: str, d: dict) -> str:
    total = d["total_ratio"]
    keys = ["population", "income", "rain", "cyclones"]
    top = max(keys, key=lambda k: abs(np.log(d[f"{k}_ratio"])))
    move = "rises" if total > 1.1 else "falls" if total < 0.9 else "stays about the same"
    return f"The expected annual figure {move} (×{total:.2f} by 2055); the biggest single driver is {DRIVER_WORD[top]} (×{d[f'{top}_ratio']:.2f})."


def main(iso: str) -> None:
    lo = iso.lower()
    fit = pack.fit_table(iso)
    drivers = pack.driver_chart(iso)
    notes = pack.flags(iso, fit)
    warming_chart(OUT / f"{lo}-pack-warming.png")
    labels = cs.case_labels()
    tabs, panes = [], []
    for i, name in enumerate(NAMES):
        t = pl.read_csv(OUT / f"{lo}-{name}-curves.csv")
        f = lambda x, n=name: cs.fmt(x, n)  # noqa: E731
        g = lambda q, y, k=2: cs.get(t, q, y, k)  # noqa: E731
        x = fit[name]
        cards = [
            ("Expected per year today", f(g("expected", 2023)), "2023 conditions"),
            (
                "Expected per year in 2055",
                f(g("expected", 2055)),
                f"{f(g('expected', 2055, 1))} to {f(g('expected', 2055, 5))} across the warming cases",
            ),
            ("Once-in-100-year level today", f(g("once_in_100", 2023)), "the year this is exceeded 1 time in 100"),
            (
                "Once-in-100-year level in 2055",
                f(g("once_in_100", 2055)),
                f"{f(g('once_in_100', 2055, 1))} to {f(g('once_in_100', 2055, 5))}",
            ),
        ]
        card_html = "".join(
            f"<div class=card><div class=cl>{a}</div><div class=cv>{b}</div><div class=cs>{c}</div></div>"
            for a, b, c in cards
        )
        fit_line = (
            f"Recorded in EM-DAT: {x['years_with_record']} years with a value, largest {f(x['largest'])}. "
            f"Mean per year 2014–23: recorded {f(x['recorded_mean_2014-23'])}, model {f(x['model_mean_2014-23'])}. "
            f"The recorded 2014–23 total sits at percentile {x['pct_2014-23']:.0f} of the model "
            f"({'inside' if x['pass_2014-23'] else 'outside'} the 5–95% range); {x['outside75']} of 34 years since 1990 fall outside the 75% range (about 8 expected)."
        )
        tabs.append(
            f"<button class='tab{' on' if i == 0 else ''}' onclick=\"show('{name}')\" id='b-{name}'>{TAB[name]}</button>"
        )
        panes.append(
            f"<section id='p-{name}' class='pane{' on' if i == 0 else ''}'><h2>{TAB[name]} <small>{UNIT[name]}</small></h2>"
            f"<div class=cards>{card_html}</div><p class=verdict>{verdict(name, drivers[name])}</p><p class=fit>{html.escape(fit_line)}</p>"
            f"<h3>How the model fits EM-DAT, and where it goes</h3><img src='{b64(OUT / f'{lo}-{name}-graph1-yearly.png')}'>"
            f"<h3>How big a bad year can get</h3><img src='{b64(OUT / f'{lo}-{name}-graph2-curves.png')}'>"
            f"<h3>Table</h3><p class=note>Central case with its 89% range in brackets; beneath it, lower-warming / higher-warming case.</p>{table_html(t, name)}</section>"
        )
    flag_html = "".join(f"<li>{n.replace('**', '')}</li>" for n in notes)
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<title>{iso}: disaster losses, deaths and people affected to 2055</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px;color:#1c1c1c}}
h1{{margin:0 0 4px}} .sub{{color:#666;margin:0 0 18px}} h2 small{{font-weight:400;color:#666;font-size:.65em}}
.key{{display:flex;gap:20px;align-items:center;background:#f6f4ef;border-radius:10px;padding:14px;margin-bottom:16px}} .key img{{width:380px;max-width:45%}}
.flags{{background:#fff7e6;border-left:4px solid #e9a23b;padding:8px 16px;margin-bottom:16px}} .flags ul{{margin:4px 0;padding-left:18px}}
.tabs{{display:flex;gap:6px;border-bottom:1px solid #ddd;margin-bottom:12px}} .tab{{border:0;background:none;padding:10px 16px;font-size:15px;cursor:pointer;border-bottom:3px solid transparent}} .tab.on{{border-color:#e9a23b;font-weight:600}}
.pane{{display:none}} .pane.on{{display:block}} .cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.card{{border:1px solid #e3e3e3;border-radius:10px;padding:10px 12px}} .cl{{font-size:12px;color:#666}} .cv{{font-size:24px;font-weight:650}} .cs{{font-size:12px;color:#777}}
.verdict{{font-size:16px;margin:14px 0 4px}} .fit,.note{{color:#555;font-size:13px}} img{{max-width:100%}}
table{{border-collapse:collapse;font-size:13px;width:100%}} th,td{{border-bottom:1px solid #eee;padding:6px 8px;text-align:right;vertical-align:top}} th:first-child{{text-align:left}} .band{{color:#888}} .range{{color:#777;font-size:12px}}
footer{{color:#777;font-size:12px;margin-top:28px;border-top:1px solid #eee;padding-top:10px}}
@media(max-width:800px){{.cards{{grid-template-columns:repeat(2,1fr)}}.key{{flex-direction:column}}.key img{{max-width:100%}}}}
</style>
<h1>{iso}: disaster losses, deaths and people affected to 2055</h1>
<p class=sub>Floods, storms and wet landslides recorded in EM-DAT, modelled year by year and projected under three warming cases.</p>
<div class=key><img src='{b64(OUT / f"{lo}-pack-warming.png")}'><div><b>Three warming cases</b><br>
<span style='color:{cs.CASE_COLOURS[1]}'>■</span> {labels[1]}<br><span style='color:{cs.CASE_COLOURS[2]}'>■</span> {labels[2]} — the best single projection<br><span style='color:{cs.CASE_COLOURS[5]}'>■</span> {labels[5]}<br>
<small>In all three, population and income follow the same middle-of-the-road path, so differences between the cases come from the climate alone. By 2055 the cases are under 1 °C apart; the economy matters more than the warming level.</small></div></div>
<div class=flags><b>Reliability</b><ul>{flag_html}</ul></div>
<div class=tabs>{"".join(tabs)}</div>{"".join(panes)}
<footer>Method: hurdle model (chance of a recorded value × its size) fitted across countries, then {iso}'s own weather years moved to each year's climate (CMIP6 change, median model). Money in constant 2025 US$; recording held at 2023. Lower/central/higher = SSP1/SSP2/SSP5 climate with SSP2 population and income. Contains EM-DAT-derived values: for internal use. Expected per year = long-run average, which is pulled up by rare very large years and so sits above the typical year.</footer>
<script>function show(n){{document.querySelectorAll('.pane').forEach(e=>e.classList.remove('on'));document.querySelectorAll('.tab').forEach(e=>e.classList.remove('on'));document.getElementById('p-'+n).classList.add('on');document.getElementById('b-'+n).classList.add('on')}}</script>
</html>"""
    path = OUT / f"{lo}-pack.html"
    path.write_text(page)
    print(path, len(page) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
