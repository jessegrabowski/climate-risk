"""
Simulated floods for past_floods_key.py: real districts, real number of floods per country, year and naming level, real number of units named per flood.

Sets: 1 no pattern anywhere (strength 0); 2 real-like flood pattern plus a separate reporting pattern unrelated to floods; 3 real-like; 4 half the countries without pattern, half strong;
5 breaks the model: a few sharp hot spots, much shorter reach than the model can draw; 11 and 12 (combined key): a posterior draw of the real pattern. Run directly: prints simulated beside real summaries.
"""

import sys

import numpy as np

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_k3 as k3
import space_time as st

SIZE = dict(
    IDN=0.65, KHM=0.5, LAO=0.6, MMR=0.3, MYS=1.0, PHL=0.9, THA=0.95, TLS=0.5, VNM=1.2
)  # from the 10 Dec fit of 2000-2012 (SD of the drawn pattern)
REACH, KM = (
    0.15,
    110.0,
)  # reach as share of the country's side (10 Dec fit); decay of named units around the flood's centre
CITIES = ["Hà Nội", "Hồ Chí Minh", "Bangkok Metropolis", "Metropolitan Manila", "Jakarta Raya"]
KEEP_CITY = dict(
    IDN=0.9, PHL=0.3, THA=0.15, VNM=0.6
)  # sets 11, 12: chance that a big city near a flood centred elsewhere is named, set from the real records
FURTHER = 0.0  # further units of a flood are drawn by distance only: with 1 (by population too) simulated floods name far more populous areas than real ones


def positions(geo):
    p = geo["atoms"].geometry.representative_point()
    return p.x.to_numpy(), p.y.to_numpy()


def patterns(geo, which: int, rng):
    if (
        which > 10
    ):  # sets 11, 12: true pattern = one posterior draw of the real 2000-2023 fit, so the big cities are as rarely named as in the data
        import zarr

        z = zarr.open("data/processed/past_floods_key/real23.zarr", mode="r")["posterior/field"]
        return np.asarray(z[which - 11, 500]).astype(float), np.zeros(z.shape[-1])
    iso = geo["atoms"]["iso"].to_numpy()
    lon, lat = positions(geo)
    flood, report = np.zeros(len(iso)), np.zeros(len(iso))
    for n, c in enumerate(sorted(set(iso))):
        i = np.flatnonzero(iso == c)
        xy = np.column_stack([lon[i] * np.cos(np.deg2rad(lat[i].mean())), lat[i]])
        xy = (xy - xy.min(0)) / max(np.ptp(xy, axis=0).max(), 1e-6)
        h = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))

        def smooth(size, h=h, i=i):
            q = np.sqrt(3) * h / REACH
            v = np.linalg.cholesky((1 + q) * np.exp(-q) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i))
            return size * (v - v.mean()) / max(v.std(), 1e-9)

        if which in (2, 3):
            flood[i] = smooth(SIZE[c])
        if which == 2:
            report[i] = smooth(0.7)
        if which == 4:
            flood[i] = smooth(1.2 if n % 2 else 0.0)
        if which == 5:
            v = np.zeros(len(i))
            for j in rng.choice(len(i), max(3, len(i) // 60), replace=False):
                v += rng.exponential(1.5) * np.exp(-0.5 * (h[j] / 0.03) ** 2)
            flood[i] = SIZE[c] * (v - v.mean()) / max(v.std(), 1e-9)
    return flood, report


def shape(geo, first=2000, last=2023):
    """Per placed real flood: country, year, level, number of units named (provinces for province-level floods, districts otherwise)."""
    r = k3.build_record(geo, k3.EVENT_SET["K3"], first, last)
    iso, par = geo["atoms"]["iso"].to_numpy(), geo["unit_of_atom"]["ADM1"]
    return [
        (iso[u[0]], y, lv, len(np.unique(par[u])) if lv == "ADM1" else len(u), u)
        for (lv, y, _), u, m in zip(r["keys"], r["unions"], r["multiplicity"], strict=False)
        for _ in range(int(m))
        if lv != "ADM0"
    ]


def simulated(geo, pop, which: int, seed: int | None = None, centres: list | None = None):
    """``seed``: another realisation of the same truth. ``centres``: list to receive each flood's true centre district."""
    rng = np.random.default_rng(1000 + which)
    flood, report = patterns(geo, which, rng)
    if seed is not None:
        rng = np.random.default_rng(seed)
    extra = np.random.default_rng(77 + which + 1000 * (seed or 0))
    iso, par = geo["atoms"]["iso"].to_numpy(), geo["unit_of_atom"]["ADM1"]
    city = np.isin(geo["adm1"]["name"].to_numpy()[par], CITIES)
    spare = np.random.default_rng(55 + which + 1000 * (seed or 0))
    lon, lat = positions(geo)
    rx = st.rx5day_z(geo)
    events = []
    for c, y, lv, n, _ in shape(geo):
        mass = np.where(iso == c, pop * np.exp(flood + report + 0.16 * rx[:, y - st.FIRST_YEAR]), 0.0)
        unit = par if lv == "ADM1" else np.arange(len(iso))
        w = np.bincount(unit, mass)
        j = np.flatnonzero(iso == c)[0]
        first = rng.choice(len(w), p=w / w.sum())
        x0, y0 = lon[unit == first].mean(), lat[unit == first].mean()
        km = 111.2 * np.hypot((lon - x0) * np.cos(np.deg2rad(y0)), lat - y0)
        d = np.bincount(unit, km, minlength=len(w)) / np.maximum(np.bincount(unit, minlength=len(w)), 1)
        with np.errstate(divide="ignore"):
            score = np.where(w > 0, FURTHER * np.log(np.maximum(w, 1e-12)), -np.inf) - d / KM + rng.gumbel(size=len(w))
        score[first] = np.inf
        pick = np.argsort(-score)[: min(n, int((w > 0).sum()))]
        assert iso[j] == c
        named = np.flatnonzero(np.isin(unit, pick) & (iso == c))
        if centres is not None:
            inside = np.where(unit == first, mass, 0.0)
            centres.append(int(extra.choice(len(inside), p=inside / inside.sum())))
        if (
            which > 10
            and not city[unit == first].any()
            and city[named].any()
            and not city[named].all()
            and spare.random() > KEEP_CITY[c]
        ):
            named = named[~city[named]]  # real records of wide floods often leave the capital out
        events.append((lv, y, named))

    def record(a, b):
        keys, unions = {}, {}
        for lv, y, u in events:
            if a <= y <= b:
                k = (lv, y, tuple(u.tolist()))
                keys[k] = keys.get(k, 0) + 1
                unions[k] = u
        o = list(keys)
        return dict(
            keys=o,
            multiplicity=np.array([keys[k] for k in o]),
            unions=[unions[k] for k in o],
            n_events=int(sum(keys.values())),
        )

    return record, flood, report, events


def summaries(geo, pop, events):
    """Spread of named units (km), population share of the named area, and how uneven naming is between provinces (SD of log(named / expected from population))."""
    iso, par = geo["atoms"]["iso"].to_numpy(), geo["unit_of_atom"]["ADM1"]
    lon, lat = positions(geo)
    km, ps, times, expect = [], [], np.zeros(par.max() + 1), np.zeros(par.max() + 1)
    for _, _, u in events:
        x, y = lon[u], lat[u]
        km.append(111.2 * np.sqrt(((x - x.mean()) * np.cos(np.deg2rad(y.mean()))) ** 2 + (y - y.mean()) ** 2).mean())
        inc = iso == iso[u[0]]
        ps.append(np.log(pop[u].sum() / pop[inc].sum()))
        p = np.unique(par[u])
        times[p] += 1
        q = np.bincount(par[inc], pop[inc], minlength=len(times))
        expect += len(p) * q / q.sum()
    out = [np.median(km), np.mean(ps)]
    pc = np.array([iso[par == k][0] for k in range(len(times))])
    return out + [
        float(np.std(np.log((times[pc == c] + 0.5) / (expect[pc == c] + 0.5))))
        for c in ("IDN", "MYS", "PHL", "THA", "VNM", "KHM", "MMR")
    ]


if __name__ == "__main__":
    import past_floods_key as pf

    geo, pop, _, _ = pf.inputs(2000, 2023)
    np.set_printoptions(legacy="1.25", suppress=True)
    print("spread km | mean log population share | unevenness between provinces IDN MYS PHL THA VNM KHM MMR")
    print("REAL ", np.round(summaries(geo, pop, [(lv, y, u) for _, y, lv, _, u in shape(geo)]), 2))
    for s in range(1, 6):
        _, f, r, ev = simulated(geo, pop, s)
        print("set", s, np.round(summaries(geo, pop, ev), 2), flush=True)
