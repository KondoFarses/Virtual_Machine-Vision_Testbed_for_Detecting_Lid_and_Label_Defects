"""All figures of the project in one place, with one consistent style.

Principles (each one fixes a concrete problem of the first version of the charts):
  * every proportion comes with a 95 % Wilson confidence interval and the sample size n;
  * values close to 1 are shown on a ZOOMED axis or as a heat map with the numbers printed in the cells
    (bars starting at 0 hide differences of a few percent);
  * one colour and one marker per method everywhere (colour-blind-safe Okabe-Ito palette), so lines never hide each other;
  * the labels follow ``app.language`` (ru / en); figures are saved as PNG and, if configured, also SVG/PDF for the article.
This module does not import any other module of the package, so any of them can import it.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

STYLE = {"formats": ("png",), "dpi": 150, "lang": "en"}

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YELLOW, BLACK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"
METHOD_STYLE = {"OpenCV": (BLUE, "o"), "neural network": (VERM, "s"), "hybrid": (GREEN, "^")}
_EXTRA = [(PURPLE, "D"), (ORANGE, "v"), (SKY, "P"), (BLACK, "X")]
MODE_STYLE = {"immediate": (VERM, "//"), "fixed_delay": (ORANGE, ".."), "compensated": (GREEN, "")}
JAR_COLORS = [BLUE, VERM, GREEN, PURPLE, ORANGE]

_TXT = {
    "en": {
        "recall": "Defects found (recall)", "frr": "Good items rejected (false reject)", "n": "n", "checks": "check",
        "zoom": "axis zoomed", "obj_err": "Object errors", "per_check_err": "Error rate per check",
        "jar": "jar type", "lid": "lid colour", "label": "label colour", "cond": "Imaging conditions",
        "far": "missed defects", "true": "true", "meas": "measured", "thr": "threshold", "offset": "lid offset, px",
        "angle": "label angle, deg", "rate": "detection rate", "thresh": "threshold", "err_rate": "error rate",
        "speed": "belt speed, m/s", "missed": "Defective objects NOT removed", "collat": "Good objects removed by mistake",
        "timeline": "Timeline", "time": "time, s", "target": "passes the pusher (± tolerance)", "capture": "photo taken",
        "cmd": "command sent", "hit_ok": "action in time", "hit_bad": "action too early / late", "tol": "tolerance",
        "terr": "Timing error of the pusher action", "terr_y": "|action time - target time|, s (log)",
        "conf": "Confusion matrix (row-normalised)", "acc_src": "Accuracy per data source", "baseline": "lazy baseline",
        "truth": "truth", "answer": "model answer", "removed": "removed", "kept": "not removed", "defect": "defect", "good": "good",
        "metric_title": "Per-check quality", "bias": "bias", "mae": "MAE",
        "zone_missed": "defect missed", "zone_false": "good part rejected",
        "cell_note": "Caution: only n={n} objects per cell. The worst cell ({k}/{n}) has a 95 % CI of {lo}–{hi}, so differences of 1–3 errors between cells may be pure chance.", "zero_zone": "thresholds with zero errors",
    },
    "ru": {
        "recall": "Найдено брака (recall)", "frr": "Годных забраковано (ложная браковка)", "n": "n", "checks": "проверка",
        "zoom": "ось увеличена", "obj_err": "Ошибки по объекту", "per_check_err": "Доля ошибок по проверкам",
        "jar": "тип банки", "lid": "цвет крышки", "label": "цвет этикетки", "cond": "Условия съёмки",
        "far": "пропущено брака", "true": "истинное", "meas": "измеренное", "thr": "порог", "offset": "смещение крышки, px",
        "angle": "угол этикетки, градусы", "rate": "доля обнаружений", "thresh": "порог", "err_rate": "доля ошибок",
        "speed": "скорость ленты, м/с", "missed": "Бракованные объекты НЕ убраны", "collat": "Годные объекты убраны по ошибке",
        "timeline": "Временная диаграмма", "time": "время, с", "target": "проходит мимо толкателя (± допуск)", "capture": "снимок",
        "cmd": "команда отправлена", "hit_ok": "действие вовремя", "hit_bad": "действие рано / поздно", "tol": "допуск",
        "terr": "Ошибка по времени срабатывания толкателя", "terr_y": "|время действия - нужное время|, с (лог.)",
        "conf": "Матрица ошибок (доли по строкам)", "acc_src": "Точность по источникам данных", "baseline": "ленивый ответ",
        "truth": "истина", "answer": "ответ модели", "removed": "убран", "kept": "не убран", "defect": "брак", "good": "годный",
        "metric_title": "Качество по проверкам", "bias": "смещение", "mae": "MAE",
        "zone_missed": "брак пропущен", "zone_false": "годное забраковано",
        "cell_note": "Осторожно: в ячейке всего n={n} объектов. У худшей ячейки ({k}/{n}) 95 % доверительный интервал {lo}–{hi}, поэтому разница в 1–3 ошибки между ячейками может быть случайной.", "zero_zone": "пороги без ошибок",
    },
}


def configure(formats=None, dpi=None, lang=None) -> None:
    if formats:
        STYLE["formats"] = tuple(formats)
    if dpi:
        STYLE["dpi"] = int(dpi)
    if lang:
        STYLE["lang"] = lang


def T(key: str) -> str:
    return _TXT.get(STYLE["lang"], _TXT["en"]).get(key, key)


plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 100})


def method_style(name: str, idx: int = 0):
    if name in METHOD_STYLE:
        return METHOD_STYLE[name]
    return _EXTRA[idx % len(_EXTRA)]


def wilson(k: float, n: float, z: float = 1.96):
    """95 % Wilson interval of a proportion. Returns (low, high, p); NaNs for n == 0."""
    if not n:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return min(p, max(0.0, c - h)), max(p, min(1.0, c + h)), p       # the point estimate always lies inside the interval


def save_figure(fig, path) -> list[Path]:
    """Save as PNG (the given path) and in every extra configured format. Returns the written files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in dict.fromkeys(("png",) + tuple(STYLE["formats"])):
        p = path.with_suffix("." + fmt)
        fig.savefig(p, dpi=STYLE["dpi"], bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# ----------------------------------------------------------------------------- 1. per-check comparison
def plot_checks(summaries: dict, path, checks=("lid_presence", "lid_centering", "label_presence", "label_skew")):
    """Recall and false-reject rate per check for one or several methods, with 95 % CI and n.
    Dots + error bars on a zoomed axis instead of bars that start at 0."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    k_methods = len(summaries)
    lows = []
    for ax, kind in zip(axes, ("recall", "frr")):
        for mi, (name, summ) in enumerate(summaries.items()):
            color, marker = method_style(name, mi)
            xs, ps, lo, hi = [], [], [], []
            for ci, c in enumerate(checks):
                m = summ["per_check"][c]
                k, n = (m["TP"], m["TP"] + m["FN"]) if kind == "recall" else (m["FP"], m["FP"] + m["TN"])
                l, h, p = wilson(k, n)
                if _nan(p):
                    continue
                xs.append(ci + (mi - (k_methods - 1) / 2) * 0.18)
                ps.append(p), lo.append(p - l), hi.append(h - p)
                ax.annotate(f"{p:.2f}", (xs[-1], p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, color=color)
            if xs:
                ax.errorbar(xs, ps, yerr=[lo, hi], fmt=marker, color=color, capsize=3, label=name, ms=6)
                if kind == "recall":
                    lows.extend(np.array(ps) - np.array(lo))
        ax.set_xticks(range(len(checks)))
        first = next(iter(summaries.values()))
        ax.set_xticklabels([f"{c}\n{T('n')}={first['per_check'][c]['n']}" for c in checks], fontsize=8)
        ax.set_title(T("recall") if kind == "recall" else T("frr"))
    if lows and min(lows) > 0.3:
        axes[0].set_ylim(max(0.0, math.floor((min(lows) - 0.05) * 20) / 20), 1.08)
        axes[0].set_title(f"{T('recall')}  [{T('zoom')}]")
    else:
        axes[0].set_ylim(0, 1.1)
    axes[1].set_ylim(-0.01, max(0.1, axes[1].get_ylim()[1]))
    handles = [Line2D([], [], marker=method_style(n, i)[1], color=method_style(n, i)[0], ls="", ms=7, label=n)
               for i, n in enumerate(summaries)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(T("metric_title") + "   (95 % CI)", fontsize=11, y=1.1)
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 2. heat maps over variants
def _heat(ax, M, rows, cols, title, vmax, fmt, cmap="Reds", cell_text=None):
    M = np.array(M, float)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = cell_text[i][j] if cell_text else ("n/a" if np.isnan(v) else fmt.format(v))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if (not np.isnan(v) and v > 0.6 * vmax) else "black")
    return im


def plot_variant_heatmaps(cross_lid: dict, cross_label: dict, by_variant: dict, path, method: str = "",
                          checks=("lid_presence", "lid_centering", "label_presence", "label_skew")):
    """(a) object error rate per jar x lid colour, (b) per jar x label colour, (c) error rate of every check per variant."""
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8])
    allv = [c["err"][i][j] / max(c["n"][i][j], 1) for c in (cross_lid, cross_label) for i in range(len(c["rows"])) for j in range(len(c["cols"]))]
    vmax = max(0.1, max(allv) if allv else 0.1)
    for gi, (cross, title) in enumerate(((cross_lid, f"{T('jar')} × {T('lid')}"), (cross_label, f"{T('jar')} × {T('label')}"))):
        ax = fig.add_subplot(gs[0, gi])
        M = [[cross["err"][i][j] / cross["n"][i][j] if cross["n"][i][j] else np.nan for j in range(len(cross["cols"]))] for i in range(len(cross["rows"]))]
        txt = [[f"{cross['err'][i][j]}/{cross['n'][i][j]}" for j in range(len(cross["cols"]))] for i in range(len(cross["rows"]))]
        _heat(ax, M, cross["rows"], cross["cols"], f"{T('obj_err')}: {title}\n(errors / {T('n')})", vmax, "{:.2f}", cell_text=txt)
    ax = fig.add_subplot(gs[0, 2])
    rows, M = [], []
    for key in ("jar_type", "lid_color", "label_color"):
        for name, st in by_variant.get(key, {}).items():
            rows.append(f"{name}")
            M.append([(1 - st["acc_" + c]) if not _nan(st["acc_" + c]) else np.nan for c in checks])
    M = np.array(M, float)
    vm = max(0.1, float(np.nanmax(M)) if M.size else 0.1)
    _heat(ax, M, rows, [c.replace("_", "\n") for c in checks], T("per_check_err"), vm, "{:.0%}")
    for edge in (5 - 0.5, 10 - 0.5):                       # separate jar / lid / label blocks
        ax.axhline(edge, color="white", lw=2)
    cells = [(cross["err"][i][j], cross["n"][i][j]) for cross in (cross_lid, cross_label)
             for i in range(len(cross["rows"])) for j in range(len(cross["cols"])) if cross["n"][i][j]]
    if cells:
        k, n = max(cells, key=lambda kn: kn[0] / kn[1])
        lo, hi, _ = wilson(k, n)
        fig.text(0.5, -0.03, T("cell_note").format(n=n, k=k, lo=f"{lo:.0%}", hi=f"{hi:.0%}"), ha="center", fontsize=8, color="#555555")
    fig.suptitle(method, fontsize=11, y=1.0)
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 3. imaging conditions as heat maps
def plot_conditions(rows_by_method: dict, path):
    cols_f1 = ["f1_lid_presence", "f1_lid_centering", "f1_label_presence", "f1_label_skew"]
    names = {"f1_lid_presence": "lid\npresence", "f1_lid_centering": "lid\ncentring", "f1_label_presence": "label\npresence",
             "f1_label_skew": "label\nskew"}
    methods = list(rows_by_method)
    first = rows_by_method[methods[0]]
    labels = [("baseline" if r["factor"] == "baseline" else f"{r['factor']} = {r['value']}") for r in first]
    fig = plt.figure(figsize=(4.6 * len(methods) + 1.2, 0.34 * len(labels) + 1.8))
    gs = fig.add_gridspec(1, 2 * len(methods), width_ratios=[4, 2] * len(methods), wspace=0.08)
    for mi, m in enumerate(methods):
        rows = rows_by_method[m]
        F = [[r[c] if not _nan(r[c]) else np.nan for c in cols_f1] for r in rows]
        E = [[r["line_far"], r["line_frr"]] for r in rows]
        ax1 = fig.add_subplot(gs[0, 2 * mi])
        ax2 = fig.add_subplot(gs[0, 2 * mi + 1])
        for ax, M, cols, cmap, vmin, vmax in ((ax1, F, [names[c] for c in cols_f1], "RdYlGn", 0.0, 1.0),
                                              (ax2, E, ["missed\ndefects", "good\nrejected"], "Reds", 0.0, 0.5)):
            M = np.array(M, float)
            ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, fontsize=7)
            ax.xaxis.tick_top()
            ax.grid(False)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels if (mi == 0 and ax is ax1) else [], fontsize=8)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M[i, j]
                    ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if (not np.isnan(v) and ((cmap == "RdYlGn" and v >= 0.9) or (cmap == "Reds" and v > 0.3))) else "black")
            prev = None
            for i, r in enumerate(rows):                    # thin separators between factors
                if prev is not None and r["factor"] != prev:
                    ax.axhline(i - 0.5, color="white", lw=2)
                prev = r["factor"]
        ax1.set_title(f"{m}  —  F1", fontsize=9, loc="left", pad=28)
        ax2.set_title("0 … 0.5", fontsize=7, loc="right", pad=28)
    fig.suptitle(T("cond"), fontsize=11, y=1.01)
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 4. detection rate vs magnitude, with CI
def _thr(thresholds: dict, method: str, key: str) -> float:
    """thresholds is either {"lid": px, "label": deg} or {method: {"lid": px, "label": deg}}."""
    t = thresholds.get(method, thresholds)
    return t[key]


def plot_severity(res_by_method: dict, thresholds: dict, path):
    """res_by_method[method] = {"lid": [{"level","n","k"}...], "label": [...]}. Each method's own decision threshold is drawn."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, xl in ((axes[0], "lid", T("offset")), (axes[1], "label", T("angle"))):
        for mi, (name, res) in enumerate(res_by_method.items()):
            color, marker = method_style(name, mi)
            xs = [r["level"] for r in res[key]]
            ci = [wilson(r["k"], r["n"]) for r in res[key]]
            ax.plot(xs, [c[2] for c in ci], marker + "-", color=color, label=name, ms=5)
            ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=color, alpha=0.18, lw=0)
            t = _thr(thresholds, name, key)
            ax.axvline(t, color=color, ls="--", lw=1)
            ax.text(t, 1.04 + 0.05 * mi, f" {T('thr')} {t:.2g}", fontsize=7, color=color, va="bottom")
        ax.set_xlabel(xl)
        n0 = next(iter(res_by_method.values()))[key][0]["n"]
        ax.set_title(f"{T('rate')}  ({T('n')}={n0} / level, 95 % CI)", pad=22)
        ax.set_ylim(-0.03, 1.08)
    axes[0].set_ylabel(T("rate"))
    axes[0].legend(loc="center right", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 5. measured vs true
def plot_measurements(data: dict, thresholds: dict, path, jar_names: list[str]):
    """data[method][kind] = {"true": [...], "meas": [...], "jar": [...]}, kind in {"offset", "angle"}.
    Dashed diagonal = perfect measurement. Red zone = a defect is missed, blue zone = a good part is rejected
    (at that method's own threshold). All methods share the same axes, so they can be compared by eye."""
    methods = list(data)
    fig, axes = plt.subplots(len(methods), 2, figsize=(10, 3.9 * len(methods)), squeeze=False)
    jar_color = {n: JAR_COLORS[i % len(JAR_COLORS)] for i, n in enumerate(jar_names)}
    limits = {}
    for kind in ("offset", "angle"):
        tmax = max((float(np.nanmax(np.abs(data[m][kind]["true"]))) for m in methods if len(data[m][kind]["true"])), default=1.0)
        limits[kind] = tmax * 1.2
    for r, mname in enumerate(methods):
        for c, kind in enumerate(("offset", "angle")):
            ax = axes[r][c]
            d = data[mname][kind]
            t, m = np.array(d["true"], float), np.array(d["meas"], float)
            thr = _thr(thresholds, mname, "lid" if kind == "offset" else "label")
            hi = max(limits[kind], thr * 2.2)
            lo = 0.0 if kind == "offset" else -hi
            ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
            miss, false = dict(color=VERM, alpha=0.13, lw=0), dict(color=SKY, alpha=0.22, lw=0)
            if kind == "offset":
                ax.add_patch(Rectangle((thr, 0), hi - thr, thr, **miss))
                ax.add_patch(Rectangle((0, thr), thr, hi - thr, **false))
            else:
                ax.add_patch(Rectangle((thr, -thr), hi - thr, 2 * thr, **miss))
                ax.add_patch(Rectangle((lo, -thr), hi - thr, 2 * thr, **miss))
                ax.add_patch(Rectangle((-thr, thr), 2 * thr, hi - thr, **false))
                ax.add_patch(Rectangle((-thr, lo), 2 * thr, hi - thr, **false))
            ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1)
            off = int(((np.abs(m) > hi) | (np.abs(t) > hi)).sum())
            for jn in jar_names:
                sel = np.array([j == jn for j in d["jar"]], bool)
                if sel.any():
                    ax.scatter(t[sel], np.clip(m[sel], lo, hi), s=9, color=jar_color[jn], alpha=0.75, label=jn, linewidths=0)
            err = m - t
            ax.set_title(f"{mname}: {T('offset') if kind == 'offset' else T('angle')}\n"
                         f"{T('mae')} = {np.nanmean(np.abs(err)):.2f},  {T('bias')} = {np.nanmean(err):+.2f}  ({T('n')}={len(t)}"
                         f"{f', {off} off-scale' if off else ''}),  {T('thr')} {thr:.2g}", fontsize=9)
            ax.set_xlabel(T("true")), ax.set_ylabel(T("meas"))
            if r == 0 and c == 1:
                ax.legend(fontsize=7, loc="upper left", markerscale=1.6)
            if r == 0 and c == 0:
                ax.legend(handles=[Rectangle((0, 0), 1, 1, **miss), Rectangle((0, 0), 1, 1, **false)],
                          labels=[T("zone_missed"), T("zone_false")], fontsize=7, loc="upper right")
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 6. threshold sweep (FAR / FRR vs threshold)
def plot_threshold_sweep(curves_by_method: dict, thresholds: dict, path):
    """curves_by_method[method][kind] = {"thr": [...], "far": [...], "frr": [...], "n_def": int, "n_good": int}.
    Solid = missed defects (FAR), dashed = good parts thrown away (FRR). Methods with identical curves are drawn once.
    The green band is the range of thresholds with ZERO errors: the wider it is, the less the result depends on the
    exact threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    names = list(curves_by_method)
    legend_methods = {}
    for ax, kind, key, xl in ((axes[0], "offset", "lid", T("offset")), (axes[1], "angle", "label", T("angle"))):
        groups = {}
        for name in names:
            d = curves_by_method[name].get(kind)
            if d:
                sig = (tuple(round(x, 6) for x in d["far"]), tuple(round(x, 6) for x in d["frr"]))
                groups.setdefault(sig, []).append(name)
        band_done = False
        for sig, grp in groups.items():
            d = curves_by_method[grp[0]][kind]
            color = method_style(grp[0], names.index(grp[0]))[0]
            legend_methods[" = ".join(grp)] = color
            ax.plot(d["thr"], d["far"], "-", color=color, lw=2.2)
            ax.plot(d["thr"], d["frr"], "--", color=color, lw=2.2)
            zero = [t for t, a_, b_ in zip(d["thr"], d["far"], d["frr"]) if a_ == 0 and b_ == 0]
            if zero and not band_done:
                ax.axvspan(min(zero), max(zero), color=GREEN, alpha=0.13, lw=0)
                ax.text((min(zero) + max(zero)) / 2, 0.5, f"{min(zero):.1f}–{max(zero):.1f}", rotation=90, ha="center", va="center",
                        fontsize=8, color="#006644")
                band_done = True
        by_thr = {}
        for name in names:
            by_thr.setdefault(round(_thr(thresholds, name, key), 3), []).append(name)
        for yi, (t, grp) in enumerate(by_thr.items()):
            color = method_style(grp[0], names.index(grp[0]))[0]
            ax.axvline(t, color=color, lw=1.2, ls=":")
            ax.text(t, 1.0 - 0.07 * yi, f" {T('thr')} {t:g}", fontsize=7, va="top", color=color)
        ax.set_xlabel(f"{T('thresh')}: {xl}")
        first = next(iter(curves_by_method.values())).get(kind) or {}
        ax.set_title(f"{T('n')}: {first.get('n_def', 0)} {T('defect')} / {first.get('n_good', 0)} {T('good')}", fontsize=9)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(T("err_rate"))
    handles = [Line2D([], [], color=c, lw=2.5, label=n) for n, c in legend_methods.items()]
    handles += [Line2D([], [], color="gray", lw=2, ls="-", label=T("far")), Line2D([], [], color="gray", lw=2, ls="--", label=T("frr").split(" (")[0]),
                Rectangle((0, 0), 1, 1, color=GREEN, alpha=0.25, label=T("zero_zone"))]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 6), fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 7. conveyor
def plot_speed_sweep(summaries: list[dict], path):
    """Grouped bars by belt speed, one bar per controller mode, with 95 % CI and the number of objects."""
    speeds = sorted({s["speed_m_s"] for s in summaries})
    modes = list(dict.fromkeys(s["mode"] for s in summaries))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    w = 0.8 / len(modes)
    for ax, key, nkey, title in ((axes[0], "missed_rejection_rate", "n_defective", T("missed")),
                                 (axes[1], "collateral_false_reject_rate", "n_good", T("collat"))):
        for mi, m in enumerate(modes):
            color, hatch = MODE_STYLE.get(m, (BLACK, ""))
            ps, lo, hi, xs = [], [], [], []
            for si, v in enumerate(speeds):
                row = next((s for s in summaries if s["mode"] == m and s["speed_m_s"] == v), None)
                if row is None or row[key] is None:
                    continue
                n = row[nkey]
                l, h, p = wilson(round(row[key] * n), n)
                xs.append(si + (mi - (len(modes) - 1) / 2) * w)
                ps.append(p), lo.append(p - l), hi.append(h - p)
            ax.bar(xs, ps, w * 0.92, color=color, hatch=hatch, edgecolor="white", label=m, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
            for x_, p_, h_ in zip(xs, ps, hi):
                ax.text(x_, min(p_ + h_ + 0.015, 1.04), f"{p_:.0%}", ha="center", fontsize=6.5)
        ax.set_xticks(range(len(speeds)))
        ax.set_xticklabels([f"{v:g}" for v in speeds])
        ax.set_xlabel(T("speed"))
        n_ = next(s[nkey] for s in summaries)
        ax.set_title(f"{title}  ({T('n')}={n_}, 95 % CI)", fontsize=9)
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel(T("err_rate"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    return save_figure(fig, path)


def plot_conveyor_timeline(logs_by_mode: dict, tol: float, path, n_items: int = 9, speed: float | None = None):
    """For the first objects: when the photo was taken, when the object passes the pusher (grey window = tolerance),
    when the command was sent (triangle) and when the pusher really acted (diamond: green = in time, red = not)."""
    modes = list(logs_by_mode)
    fig, axes = plt.subplots(len(modes), 1, figsize=(10, 2.5 * len(modes) + 0.6), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, modes):
        log = logs_by_mode[mode][:n_items]
        for r, e in enumerate(log):
            ax.add_patch(Rectangle((e["t_target"] - tol, r - 0.32), 2 * tol, 0.64, color="#BBBBBB", lw=0))
            ax.plot(e["t_capture"], r, "o", color="black", ms=3.5)
            if e["t_command"] is not None:
                ax.plot(e["t_command"], r, "v", color=BLUE, ms=6)
                ok = e["timing_error"] <= tol
                ax.plot([e["t_command"], e["t_actual"]], [r, r], "-", color="#888888", lw=0.8)
                ax.plot(e["t_actual"], r, "D", color=GREEN if ok else VERM, ms=6)
            tag = (T("defect") if e["gt_ng"] else T("good")) + (f"  ✓ {T('removed')}" if e["removed"] else (f"  ✗ {T('kept')}" if e["gt_ng"] else ""))
            ax.text(1.005, r, tag, transform=ax.get_yaxis_transform(), fontsize=7, va="center",
                    color=(VERM if (e["gt_ng"] and not e["removed"]) or (not e["gt_ng"] and e["removed"]) else "#444444"))
        ax.set_yticks(range(len(log)))
        ax.set_yticklabels([f"#{e['item_id']}" for e in log], fontsize=7)
        ax.invert_yaxis()
        s = None
        ax.set_title(f"{mode}" + (f"   ({speed:g} m/s)" if speed else ""), loc="left", fontsize=10, color=MODE_STYLE.get(mode, (BLACK,))[0])
        ax.grid(axis="x", alpha=0.25)
    axes[-1].set_xlabel(T("time"))
    h = [Line2D([], [], marker="o", color="black", ls="", ms=4, label=T("capture")),
         Rectangle((0, 0), 1, 1, color="#BBBBBB", label=T("target")),
         Line2D([], [], marker="v", color=BLUE, ls="", ms=6, label=T("cmd")),
         Line2D([], [], marker="D", color=GREEN, ls="", ms=6, label=T("hit_ok")),
         Line2D([], [], marker="D", color=VERM, ls="", ms=6, label=T("hit_bad"))]
    fig.legend(handles=h, fontsize=8, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_figure(fig, path)


def plot_timing_errors(logs_by_mode: dict, tol: float, path, speed: float | None = None):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    modes, data = [], []
    rng = np.random.default_rng(0)
    for m, log in logs_by_mode.items():
        errs = [max(e["timing_error"], 1e-4) for e in log if e["timing_error"] is not None]
        if errs:
            modes.append(m), data.append(errs)
    bp = ax.boxplot(data, positions=range(len(data)), widths=0.5, showfliers=False, patch_artist=True)
    for patch, m in zip(bp["boxes"], modes):
        patch.set_facecolor(MODE_STYLE.get(m, (BLACK,))[0]), patch.set_alpha(0.35)
    for i, errs in enumerate(data):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(errs)), errs, s=6, color=MODE_STYLE.get(modes[i], (BLACK,))[0], alpha=0.6, linewidths=0)
    ax.axhspan(1e-4, tol, color=GREEN, alpha=0.12, lw=0)
    ax.axhline(tol, color="black", ls=":", lw=1)
    ax.text(len(data) - 0.5, tol, f" {T('tol')} {tol:g} s", fontsize=7, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels([f"{m}\n{T('n')}={len(d)}" for m, d in zip(modes, data)], fontsize=8)
    ax.set_ylabel(T("terr_y"))
    ax.set_title(T("terr") + (f"  ({speed:g} m/s)" if speed else ""))
    fig.tight_layout()
    return save_figure(fig, path)


# ----------------------------------------------------------------------------- 8. real data
def plot_real_task(res: dict, split: str, path):
    """Row-normalised confusion matrix (with counts) and accuracy per data source against the lazy baseline."""
    classes = res["classes"]
    C = np.array(res["confusion"], float)
    rows_sum = C.sum(axis=1, keepdims=True)
    R = np.divide(C, rows_sum, out=np.zeros_like(C), where=rows_sum > 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c} ({int(s)})" for c, s in zip(classes, rows_sum[:, 0])])
    ax.set_xlabel(T("answer")), ax.set_ylabel(T("truth"))
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{int(C[i, j])}\n{R[i, j]:.0%}" if rows_sum[i, 0] else "", ha="center", va="center", fontsize=8,
                    color="white" if R[i, j] > 0.55 else "black")
    ax.set_title(f"{T('conf')}\n{res['task']} / {split}", fontsize=9)
    ax = axes[1]
    ds = sorted(res["per_dataset"].items())
    ys = np.arange(len(ds))
    accs = [v["accuracy"] for _, v in ds]
    bars = ax.barh(ys, accs, color=BLUE, alpha=0.85)
    for y, (name, v), a in zip(ys, ds, accs):
        l, h, p = wilson(round(a * v["n"]), v["n"])
        ax.errorbar([p], [y], xerr=[[p - l], [h - p]], color="black", capsize=2, lw=0.8)
        ax.text(1.02, y, f"{T('n')}={v['n']}", va="center", fontsize=7)
    ax.axvline(res["majority_baseline"] or 0, color=VERM, ls="--", lw=1.2)
    ax.text(res["majority_baseline"] or 0, len(ds) - 0.35, f" {T('baseline')}", color=VERM, fontsize=7, va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([n for n, _ in ds], fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_title(T("acc_src"), fontsize=9)
    fig.tight_layout()
    return save_figure(fig, path)
