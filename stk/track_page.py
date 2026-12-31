"""실전 성과 페이지 (site/track.html): 기록해 둔 과거 예측을 실제 주가와 비교해 보여 줍니다.

- 요약: 50%·90% 구간 적중률, 평균 PIT, 단순 기준(랜덤워크) 대비 점수, 서로 다른 평가 날짜 수(실질 표본)
- 날짜별: 같은 날 평가한 종목들이 범위의 어디에 떨어졌는지(100% 누적 막대)와 같은 기간 SPY 수익률
- 예측 기간 × 체크포인트별 표 (1개월·6개월 예측의 1주 체크포인트가 겹쳐 합계가 부풀지 않도록)
- PIT 분포: 잘 보정된 예측이면 10개 칸이 고르게 채워집니다
- 종목별 예측 vs 실제: 날짜마다 그날 예측한 1주 뒤 50%·90% 범위(막대)와 실제 주가(선)

외부 라이브러리 없이 인라인 SVG 로 그리며, 라이트/다크 모드를 따릅니다.
"""

from __future__ import annotations

import html
import math
from datetime import datetime

import numpy as np
import pandas as pd

from .html_report import CSS as REPORT_CSS
from .market import BAND_STUDY_URL as STUDY_URL
from .report import DISCLAIMER, pct
from .tracking import SKILL_MIN_DATES, TrackResult, breakdown, by_date, by_symbol, unique_evaluations
from .watch import DASH_CSS

e = html.escape
MAX_DATES = 60

TRACK_CSS = r"""
.wrap{max-width:1180px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:4px 0 6px}
.tile{border:1px solid var(--grid);border-radius:10px;padding:10px 12px;background:var(--surface)}
.tile .l{font-size:12px;color:var(--text2)}.tile .v{font-size:24px;font-weight:650;letter-spacing:-.01em}
.tile .t{font-size:12px;color:var(--muted)}
.gauge{position:relative;height:8px;border-radius:4px;background:var(--grid);margin-top:6px}
.gauge i{position:absolute;top:0;bottom:0;left:0;border-radius:4px;background:var(--text2)}
.gauge b{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text)}
.scroll{overflow-x:auto}
table.tr{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
table.tr th,table.tr td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
table.tr th{font-size:12px;color:var(--text2);font-weight:600}
table.tr th:first-child,table.tr td:first-child,table.tr td.l,table.tr th.l{text-align:left}
.off{color:var(--s7)}
.pit .bar{fill:var(--s0)}.pit .bar:hover{fill-opacity:.8}
.ax text{fill:var(--muted);font-size:11px}.ax line,.ax path{stroke:var(--axis)}
.ref{stroke:var(--text);stroke-width:1.2;stroke-dasharray:4 3}
.grid-sm{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
.sm{border:1px solid var(--grid);border-radius:10px;padding:8px 10px 6px;background:var(--surface)}
.sm h3{margin:0;font-size:14px;display:flex;justify-content:space-between;gap:8px}
.sm h3 a{color:var(--text);text-decoration:none;border-bottom:1px solid var(--axis)}
.sm h3 span{font-weight:400;font-size:12px;color:var(--text2)}
.sm .b90{fill:var(--band);fill-opacity:calc(var(--band90) * 2)}
.sm .b50{fill:var(--band);fill-opacity:calc(var(--band50) * 2)}
.sm .px{fill:none;stroke:var(--text);stroke-width:1.5}
.sm .hitpt{fill:var(--text);stroke:var(--surface);stroke-width:2}
.sm .misspt{fill:var(--s7);stroke:var(--surface);stroke-width:2}
.sm .hov:hover .b50,.sm .hov:hover .b90{fill:var(--s0)}
.tkey{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text2);margin:0 0 10px}
.tkey i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin-right:5px;background:var(--band)}
.tkey i.k90{opacity:.35}.tkey i.k50{opacity:.65}.tkey i.kpx{height:2px;background:var(--text);border-radius:0;vertical-align:3px}
.tkey i.kmiss{width:9px;height:9px;border-radius:50%;background:var(--s7)}
.tiles.five{grid-template-columns:repeat(5,1fr)}
.minw{min-width:560px;max-width:760px}
.dt text{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.dt text.v{fill:var(--text);font-weight:600;paint-order:stroke;stroke:var(--surface);stroke-width:3px;stroke-linejoin:round}
.dt text.pl{fill:var(--text2);font-weight:600}
.dt .lo{fill:var(--s7)}.dt .hi{fill:var(--s0)}
.dt .o{fill:var(--band);fill-opacity:calc(var(--band90) * 2)}
.dt .c{fill:var(--band);fill-opacity:calc(var(--band50) * 2.4)}
.dt .mk{fill:var(--text2);fill-opacity:.8}
.dt .hit{fill:transparent}.dt .col:hover .hit{fill:var(--text);fill-opacity:.06}
.dt .gl{stroke:var(--grid)}.dt .zl{stroke:var(--axis)}
.tkey i.klo{background:var(--s7)}.tkey i.khi{background:var(--s0)}.tkey i.ko{opacity:.32}.tkey i.kc{opacity:.72}
.tkey i.kmk{background:var(--text2);opacity:.8}
h3.sub{font-size:13px;margin:14px 0 6px}h3.sub span{font-weight:400;color:var(--text2);margin-left:6px;font-size:12px}
details.tview{margin:4px 0 6px;font-size:12.5px}details.tview summary{cursor:pointer;color:var(--text2);font-size:12px}
@media (max-width:760px){.tiles{grid-template-columns:repeat(2,1fr)}.tiles.five{grid-template-columns:repeat(2,1fr)}}
"""


def _tile(label: str, value: str, target: str, frac: float | None = None, goal: float | None = None) -> str:
    gauge = ""
    if frac is not None and math.isfinite(frac):
        g = f'<b style="left:calc({goal * 100:.1f}% - 1px)"></b>' if goal is not None else ""
        gauge = f'<div class="gauge" aria-hidden="true"><i style="width:{min(max(frac, 0), 1) * 100:.1f}%"></i>{g}</div>'
    return f'<div class="tile"><div class="l">{e(label)}</div><div class="v">{e(value)}</div><div class="t">{e(target)}</div>{gauge}</div>'


def _flag(v: float, goal: float, tol: float) -> str:
    """목표에서 tol 이상 벗어나면 강조 (색 + '!' 표시로 색만으로 구분하지 않음)."""
    if not math.isfinite(v):
        return "-"
    txt = pct(v, False, 0)
    return f'<span class="off">{txt} !</span>' if abs(v - goal) >= tol else txt


def _pit_svg(pits: np.ndarray, width: int = 520, height: int = 190) -> str:
    bins = np.histogram(np.clip(pits, 0, 0.999999), bins=10, range=(0, 1))[0]
    n = int(bins.sum())
    expect = n / 10
    top = max(bins.max(), expect) * 1.15 or 1
    ml, mr, mt, mb = 34, 8, 10, 26
    pw, ph = width - ml - mr, height - mt - mb
    bw = pw / 10
    y = lambda v: mt + ph - v / top * ph  # noqa: E731
    parts = [f'<svg class="pit" viewBox="0 0 {width} {height}" role="img" aria-label="PIT 분포 막대그래프" '
             f'style="width:100%;max-width:{width}px;height:auto">']
    ticks = sorted({0, int(round(expect)), int(bins.max())})
    parts.append('<g class="ax">')
    for t in ticks:
        parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke-opacity=".5"/>'
                     f'<text x="{ml - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t}</text>')
    for i in range(0, 11, 2):
        parts.append(f'<text x="{ml + i * bw:.1f}" y="{height - 8}" text-anchor="middle">{i / 10:.1f}</text>')
    parts.append("</g>")
    for i, c in enumerate(bins):
        x0 = ml + i * bw + 1
        h = ph * c / top
        r = min(4, h / 2, (bw - 2) / 2)
        x1, yb = x0 + bw - 2, mt + ph
        yt = yb - h
        # 위쪽 모서리만 둥글게 (기준선에 붙은 쪽은 각지게)
        d = (f"M{x0:.1f},{yb:.1f}V{yt + r:.1f}Q{x0:.1f},{yt:.1f} {x0 + r:.1f},{yt:.1f}H{x1 - r:.1f}"
             f"Q{x1:.1f},{yt:.1f} {x1:.1f},{yt + r:.1f}V{yb:.1f}Z") if c else ""
        parts.append(f'<g><title>PIT {i / 10:.1f}–{(i + 1) / 10:.1f}: {c}건 ({c / n:.0%})</title>'
                     f'<rect x="{x0 - 1:.1f}" y="{mt}" width="{bw:.1f}" height="{ph}" fill="transparent"/>'
                     + (f'<path class="bar" d="{d}"/>' if d else "") + "</g>")
    parts.append(f'<line class="ref" x1="{ml}" x2="{ml + pw}" y1="{y(expect):.1f}" y2="{y(expect):.1f}">'
                 f'<title>고르게 맞을 때 칸마다 {expect:.1f}건</title></line>')
    parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" stroke="var(--axis)"/></svg>')
    return "".join(parts)


def _rounded_top(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """위쪽 모서리만 둥근 막대 (기준선 쪽은 각지게)."""
    r = max(0.0, min(r, h / 2, w / 2))
    return (f"M{x:.1f},{y + h:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}H{x + w - r:.1f}"
            f"Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y + h:.1f}Z")


def _rounded_bottom(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """아래쪽 모서리만 둥근 막대 (음수 막대: 기준선이 위)."""
    r = max(0.0, min(r, h / 2, w / 2))
    return (f"M{x:.1f},{y:.1f}V{y + h - r:.1f}Q{x:.1f},{y + h:.1f} {x + r:.1f},{y + h:.1f}H{x + w - r:.1f}"
            f"Q{x + w:.1f},{y + h:.1f} {x + w:.1f},{y + h - r:.1f}V{y:.1f}Z")


def _nice_lim(v: float) -> float:
    for step in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50):
        if v <= step:
            return step
    return float(math.ceil(v * 10) / 10)


SEGMENTS = (("below", "lo", "90% 범위 아래"), ("low", "o", "50~90% 사이 (아래)"), ("in50", "c", "50% 범위 안"),
            ("high", "o", "50~90% 사이 (위)"), ("above", "hi", "90% 범위 위"))


def _dates_svg(rows: pd.DataFrame, width: int = 720) -> str:
    """위: 날짜마다 종목들이 떨어진 자리(100% 누적, 아래부터 90% 아래 → 90% 위). 아래: 같은 기간 SPY 수익률.
    두 칸은 x 축(날짜)만 공유하고 y 축은 따로 (한 칸에 두 축을 겹치지 않음)."""
    n = len(rows)
    ml, mr, mt = 40, 10, 8
    top_h, gap, bot_h, mb = 170, 40, 84, 22
    pw = width - ml - mr
    slot = pw / max(n, 1)
    bw = max(2.0, min(24.0, slot * 0.72))
    height = mt + top_h + gap + bot_h + mb
    y0 = mt + top_h
    yt = lambda f: y0 - f * top_h  # noqa: E731
    mkt = rows["market"].to_numpy(dtype=float)
    fin = mkt[np.isfinite(mkt)]
    lim = _nice_lim(max(float(np.abs(fin).max()) * 1.08, 0.01)) if len(fin) else 0.05
    zb = mt + top_h + gap + bot_h / 2
    yb = lambda r: zb - r / lim * (bot_h / 2)  # noqa: E731
    out = [f'<svg class="dt" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="날짜별 범위 적중 분포 {n}개 날짜와 같은 기간 SPY 수익률" style="width:100%;height:auto">']
    for f, lbl in ((0, "0%"), (0.5, "50%"), (1, "100%")):
        out.append(f'<line class="gl" x1="{ml}" x2="{ml + pw}" y1="{yt(f):.1f}" y2="{yt(f):.1f}"/>'
                   f'<text x="{ml - 6}" y="{yt(f) + 4:.1f}" text-anchor="end">{lbl}</text>')
    top_label = mt + top_h + gap - 10
    out.append(f'<text class="pl" x="{ml}" y="{top_label:.1f}">같은 기간 SPY 수익률</text>')
    for v in (lim, -lim):
        out.append(f'<line class="gl" x1="{ml}" x2="{ml + pw}" y1="{yb(v):.1f}" y2="{yb(v):.1f}"/>'
                   f'<text x="{ml - 6}" y="{yb(v) + 4:.1f}" text-anchor="end">{v:+.0%}</text>')
    out.append(f'<line class="zl" x1="{ml}" x2="{ml + pw}" y1="{zb:.1f}" y2="{zb:.1f}"/>'
               f'<text x="{ml - 6}" y="{zb + 4:.1f}" text-anchor="end">0</text>')
    i_max = int(np.nanargmax(mkt)) if len(fin) and np.nanmax(mkt) > 0 else None
    i_min = int(np.nanargmin(mkt)) if len(fin) and np.nanmin(mkt) < 0 else None
    step = max(1, math.ceil(n / 7))
    for k, r in enumerate(rows.itertuples()):
        cx = ml + (k + 0.5) * slot
        x = cx - bw / 2
        m = r.market if r.market == r.market else None
        tip = (f"{r.as_of} 예측 → {r.date} ({r.checkpoint}) · {r.n}종목\n"
               f"90% 아래 {r.below} · 50~90% 아래 {r.low} · 50% 안 {r.in50} · 50~90% 위 {r.high} · 90% 위 {r.above}\n"
               f"50% 적중 {r.cov50:.0%} · 90% 적중 {r.cov90:.0%}"
               + (f" · 단순 기준 대비 {r.skill:+.1%}" if r.skill == r.skill else "")
               + (f" · SPY {m:+.1%}" if m is not None else ""))
        out.append(f'<g class="col"><title>{e(tip)}</title>'
                   f'<rect class="hit" x="{ml + k * slot:.1f}" y="{mt}" width="{slot:.1f}" height="{top_h + gap + bot_h:.1f}"/>')
        cum = 0.0
        counts = [int(getattr(r, key)) for key, _, _ in SEGMENTS]
        top_k = max((i for i, c in enumerate(counts) if c), default=-1)
        for i, ((_key, cls, _lbl), c) in enumerate(zip(SEGMENTS, counts)):
            if not c:
                continue
            f = c / r.n
            ya, yz = yt(cum + f), yt(cum)
            cum += f
            y_top, h = ya + 1, max(yz - ya - 2, 0.8)   # 2px 간격 (위·아래 1px 씩)
            if i == top_k:
                out.append(f'<path class="{cls}" d="{_rounded_top(x, y_top, bw, h)}"/>')
            else:
                out.append(f'<rect class="{cls}" x="{x:.1f}" y="{y_top:.1f}" width="{bw:.1f}" height="{h:.1f}"/>')
        if m is not None:
            hgt = abs(yb(m) - zb)
            if hgt >= 0.5:
                d = _rounded_top(x, yb(m), bw, hgt) if m > 0 else _rounded_bottom(x, zb, bw, hgt)
                out.append(f'<path class="mk" d="{d}"/>')
            if k in (i_max, i_min):
                ty = yb(m) - 5 if m > 0 else yb(m) + 13
                anchor = "start" if k < n / 2 else "end"
                tx = x if anchor == "start" else x + bw
                out.append(f'<text class="v" x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}">{m:+.1%}</text>')
        out.append("</g>")
        if k % step == 0:
            out.append(f'<text x="{cx:.1f}" y="{height - 6}" text-anchor="middle">{pd.Timestamp(r.date):%m-%d}</text>')
    for f, side in ((0.05, "아래"), (0.95, "위")):
        out.append(f'<line class="ref" x1="{ml}" x2="{ml + pw}" y1="{yt(f):.1f}" y2="{yt(f):.1f}" pointer-events="none">'
                   f'<title>잘 맞는 예측이면 90% 범위 {side}로 벗어나는 몫이 평균 5%</title></line>')
    out.append("</svg>")
    return "".join(out)


def _dates_table(rows: pd.DataFrame) -> str:
    body = "".join(
        f'<tr><td class="l">{e(r.as_of)} → {e(r.date)}</td><td>{r.n}</td><td>{r.below}</td><td>{r.low}</td><td>{r.in50}</td>'
        f'<td>{r.high}</td><td>{r.above}</td><td>{pct(r.cov50, False, 0)}</td><td>{pct(r.cov90, False, 0)}</td>'
        f'<td>{pct(r.skill) if r.skill == r.skill else "-"}</td><td>{pct(r.market) if r.market == r.market else "-"}</td></tr>'
        for r in rows.iloc[::-1].itertuples())
    return ('<div class="scroll"><table class="tr"><thead><tr><th class="l">예측일 → 평가 날짜</th><th>종목</th><th>90% 아래</th>'
            '<th>50~90% 아래</th><th>50% 안</th><th>50~90% 위</th><th>90% 위</th><th>50% 적중</th><th>90% 적중</th>'
            f'<th>단순 기준 대비</th><th>SPY</th></tr></thead><tbody>{body}</tbody></table></div>')


def _skill_tile(sc: dict) -> str:
    v = sc.get("skill", float("nan"))
    value = pct(v) if v is not None and v == v else "-"
    return _tile(f"단순 기준 대비 ({sc.get('checkpoint', '1주')})", value,
                 f"{sc.get('label', '평가 대기')} · 0보다 크면 랜덤워크보다 나음")


DATES_NOTE = ("같은 날 평가한 종목들은 시장과 함께 움직입니다. SPY 가 크게 내린 주에는 여러 종목이 한꺼번에 범위 아래로(빨강), "
              "크게 오른 주에는 위로(파랑) 벗어납니다. 2017~2026 백테스트에서도 그 주 SPY 가 3% 넘게 내린 날은 1주 90% 범위 적중률이 "
              "76%, 3% 넘게 오른 날은 81%였습니다(전체 91%). 그래서 적중률은 하루하루가 아니라 여러 주에 걸쳐 봐야 합니다. "
              "점선 = 잘 맞는 예측일 때 빨강·파랑이 평균적으로 차지하는 몫(각 5%).")


def _dates_section(bd: pd.DataFrame) -> str:
    if bd is None or bd.empty:
        return ""
    days = (pd.to_datetime(bd["date"]) - pd.to_datetime(bd["as_of"])).dt.days
    order = days.groupby(bd["checkpoint"]).median().sort_values().index
    blocks = []
    for cp in order:
        rows = bd[bd["checkpoint"] == cp]
        shown = rows.tail(MAX_DATES)
        more = f" (최근 {len(shown)}개)" if len(rows) > len(shown) else ""
        blocks.append(f'<h3 class="sub">{e(cp)} 뒤 평가<span>평가 날짜 {len(rows)}일{more}</span></h3>'
                      f'<div class="scroll"><div class="minw">{_dates_svg(shown)}</div></div>'
                      f'<details class="tview"><summary>표로 보기</summary>{_dates_table(shown)}</details>')
    key = ('<div class="tkey"><span><i class="klo"></i>90% 범위 아래</span><span><i class="ko"></i>50~90% 사이</span>'
           '<span><i class="kc"></i>50% 범위 안</span><span><i class="khi"></i>90% 범위 위</span>'
           '<span><i class="kmk"></i>같은 기간 SPY 수익률</span></div>')
    return ('<section class="card"><h2>날짜별 — 어디에 떨어졌나 <span class="h-sub">같은 날 평가한 종목들을 막대 하나로 · '
            f'막대를 가리키면 상세</span></h2>{key}{"".join(blocks)}<p class="note">{e(DATES_NOTE)}</p></section>')


def _symbol_svg(sym: str, ev: pd.DataFrame, prices: pd.Series | None, width: int = 260, height: int = 120) -> str:
    """그날 예측한 1주 뒤 범위(막대, 목표 날짜에 표시)와 실제 종가(선)."""
    rows = ev.sort_values("date")
    keep = sorted(rows["date"].unique())[-MAX_DATES:]  # 오래되면 최근 날짜만 (막대가 너무 가늘어지지 않게)
    rows = rows[rows["date"].isin(keep)]
    dates = pd.to_datetime(rows["date"])
    lo90 = (rows["lo90"] + 1) * rows["base_price"]
    hi90 = (rows["hi90"] + 1) * rows["base_price"]
    lo50 = (rows["lo50"] + 1) * rows["base_price"]
    hi50 = (rows["hi50"] + 1) * rows["base_price"]
    real = (rows["realized_return"] + 1) * rows["base_price"]
    start = pd.to_datetime(rows["as_of"]).min()
    end = dates.max()
    px = prices.loc[start:end] if prices is not None else pd.Series(dtype=float)
    vals = np.concatenate([lo90.values, hi90.values, px.values if len(px) else real.values])
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    pad = (vmax - vmin) * 0.06 or vmax * 0.02
    vmin, vmax = vmin - pad, vmax + pad
    ml, mr, mt, mb = 6, 40, 6, 16
    pw, ph = width - ml - mr, height - mt - mb
    t0, t1 = start.value, max(end.value, start.value + 1)
    X = lambda d: ml + (pd.Timestamp(d).value - t0) / (t1 - t0) * pw  # noqa: E731
    Y = lambda v: mt + (vmax - v) / (vmax - vmin) * ph  # noqa: E731
    nd = max(len(set(dates)), 1)
    bw = max(2.0, min(8.0, pw / (nd * 1.8)))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{e(sym)} 예측 범위와 실제 주가" '
           f'style="width:100%;height:auto">']
    for v in (vmin + pad, vmax - pad):
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{width - mr + 4}" y="{Y(v) + 4:.1f}" font-size="10" fill="var(--muted)">{v:,.0f}</text>')
    # 같은 목표 날짜에 기간만 다른 예측(1개월·6개월)이 겹치면 첫 것만 그림
    seen = set()
    for i, (_, r) in enumerate(rows.iterrows()):
        key = r["date"]
        if key in seen:
            continue
        seen.add(key)
        x = X(dates.iloc[i]) - bw / 2
        inside = "50%·90% 안" if r["in50"] else ("90% 안" if r["in90"] else "90% 밖")
        tip = (f"{r['as_of']} 예측 → {r['date']} ({r['checkpoint']})\n90% {lo90.iloc[i]:,.2f}–{hi90.iloc[i]:,.2f} · "
               f"50% {lo50.iloc[i]:,.2f}–{hi50.iloc[i]:,.2f}\n실제 {real.iloc[i]:,.2f} ({inside})")
        out.append(f'<g class="hov"><title>{e(tip)}</title>'
                   f'<rect class="b90" x="{x:.1f}" y="{Y(hi90.iloc[i]):.1f}" width="{bw:.1f}" '
                   f'height="{max(Y(lo90.iloc[i]) - Y(hi90.iloc[i]), 1):.1f}" rx="1.5"/>'
                   f'<rect class="b50" x="{x:.1f}" y="{Y(hi50.iloc[i]):.1f}" width="{bw:.1f}" '
                   f'height="{max(Y(lo50.iloc[i]) - Y(hi50.iloc[i]), 1):.1f}" rx="1.5"/></g>')
    if len(px) > 1:
        pts = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in px.items())
        out.append(f'<polyline class="px" points="{pts}"/>')
    seen = set()
    for i, (_, r) in enumerate(rows.iterrows()):
        if r["date"] in seen:
            continue
        seen.add(r["date"])
        cls = "hitpt" if r["in90"] else "misspt"
        rad = 3.2 if r["in90"] else 4.2
        out.append(f'<circle class="{cls}" cx="{X(dates.iloc[i]):.1f}" cy="{Y(real.iloc[i]):.1f}" r="{rad}" pointer-events="none"/>')
    out.append(f'<text x="{ml}" y="{height - 3}" font-size="10" fill="var(--muted)">{start:%m-%d}</text>'
               f'<text x="{ml + pw}" y="{height - 3}" font-size="10" fill="var(--muted)" text-anchor="end">{end:%m-%d}</text>')
    out.append("</svg>")
    return "".join(out)


def render_track_page(track: TrackResult, generated: datetime | None = None, back: str = "index.html",
                      symbol_href: str | None = None) -> str:
    generated = generated or datetime.now()
    s = track.summary
    ev = track.evaluations
    head = (f'<header class="top"><p class="note"><a href="{e(back)}">← 처음으로</a></p>'
            '<h1>실전 성과 <span class="h-sub">기록해 둔 과거 예측 vs 실제 주가</span></h1>'
            f'<p class="meta">생성 {generated:%Y-%m-%d %H:%M} · 예측 기록 {s["records"]}건 · 평가 {s["evaluated"]}개 · '
            f'대기 {s["pending"]}개</p></header>')
    if not s.get("evaluated"):
        body = ('<section class="card"><p>아직 날짜가 지난 체크포인트가 없습니다. 예측 후 1주가 지나면 '
                '실제 주가와 비교한 결과가 여기에 쌓입니다.</p></section>')
        return _page(head + body)

    nd = s.get("target_dates", 0)
    uniq = unique_evaluations(ev)   # 요약 지표(summary)와 같은 기준
    sc = s.get("skill_check") or {}
    tiles = "".join([
        _tile("50% 구간 적중률", pct(s["coverage50"], False, 1), "목표 50% — 실제가 예측 범위 가운데 절반 안에 든 비율",
              s["coverage50"], 0.5),
        _tile("90% 구간 적중률", pct(s["coverage90"], False, 1), "목표 90% — 넓은 범위 안에 든 비율", s["coverage90"], 0.9),
        _tile("평균 PIT", f"{s['mean_pit']:.2f}", "목표 0.50 — 높으면 실제가 예측보다 위쪽", s["mean_pit"], 0.5),
        _skill_tile(sc),
        _tile("서로 다른 평가 날짜", f"{nd}일", f"중복 제외 평가 {len(uniq)}개가 이 날짜들에 몰려 있음"),
    ])
    caution = ""
    if nd < 20:
        caution = (f'<p class="note">※ 평가가 {nd}개 날짜에만 몰려 있습니다. 같은 날 20종목이 함께 움직이므로 '
                   '실질 표본은 날짜 수에 가깝고, 최소 몇 주는 쌓여야 의미 있는 판단이 가능합니다.</p>')
    caution += ('<p class="note">단순 기준 = 기대수익률 0, 직전 5년 변동성의 정규분포(랜덤워크). 모델과 같은 5~95% 19개 분위로 '
                '점수(분위 점수, 낮을수록 좋음)를 매겨 비교합니다. 판정은 1주 평가 날짜가 '
                f'{sc.get("min_dates", SKILL_MIN_DATES)}일 이상 쌓인 뒤 날짜별 점수 차이로 합니다 — 결과를 보기 전에 정한 규칙 '
                f'(<a href="{STUDY_URL}">점검 문서</a>).</p>')

    bd = breakdown(ev)
    brow = "".join(
        f'<tr><td class="l">{r.horizon}거래일</td><td class="l">{e(r.checkpoint)}</td><td>{r.n}</td><td>{r.dates}</td>'
        f'<td>{_flag(r.cov50, 0.5, 0.15 if r.dates >= 5 else 9)}</td><td>{_flag(r.cov90, 0.9, 0.10 if r.dates >= 5 else 9)}</td><td>{r.pit:.2f}</td>'
        f'<td>{pct(r.skill) if r.skill == r.skill else "-"}</td>'
        f'<td>{pct(r.hit, False, 0) if r.hit == r.hit else "-"}</td></tr>' for r in bd.itertuples())
    btable = ('<div class="scroll"><table class="tr"><thead><tr><th class="l">예측 기간</th><th class="l">체크포인트</th>'
              '<th>평가 수</th><th>날짜 수</th><th>50% 적중</th><th>90% 적중</th><th>평균 PIT</th><th>단순 기준 대비</th><th>방향 적중(만기)</th>'
              f'</tr></thead><tbody>{brow}</tbody></table></div>'
              '<p class="note">"!" = 목표에서 크게 벗어남 (50% 구간 ±15%p, 90% 구간 −10%p 이상). 평가 날짜가 5일 미만인 줄은 표시하지 않습니다.</p>')

    sym = by_symbol(uniq)
    srow = "".join(
        f'<tr><td class="l">{e(r.symbol)}</td><td>{r.n}</td><td>{pct(r.cov50, False, 0)}</td>'
        f'<td>{pct(r.cov90, False, 0)}</td><td>{r.pit:.2f}</td><td>{e(str(r.last))}</td></tr>' for r in sym.itertuples())
    stable = ('<div class="scroll"><table class="tr"><thead><tr><th class="l">종목</th><th>평가 수</th><th>50% 적중</th>'
              f'<th>90% 적중</th><th>평균 PIT</th><th>마지막 평가일</th></tr></thead><tbody>{srow}</tbody></table></div>')

    # 종목별 차트: 가장 짧은 체크포인트(보통 1주)만
    ev = ev.assign(_days=(pd.to_datetime(ev["date"]) - pd.to_datetime(ev["as_of"])).dt.days)
    first_cp = ev.groupby("checkpoint")["_days"].median().idxmin()
    sub = ev[ev["checkpoint"] == first_cp].sort_values("horizon")
    cards = []
    for symbol, g in sub.groupby("symbol"):
        n90 = g.drop_duplicates("date")["in90"]
        name = (f'<a href="{e(symbol_href.format(sym=symbol))}">{e(symbol)}</a>' if symbol_href else e(symbol))
        cards.append(f'<div class="sm"><h3>{name}<span>90% 안 {int(n90.sum())}/{len(n90)}</span></h3>'
                     f'{_symbol_svg(symbol, g, track.prices.get(symbol))}</div>')
    key = ('<div class="tkey"><span><i class="k90"></i>90% 범위</span><span><i class="k50"></i>50% 범위</span>'
           '<span><i class="kpx"></i>실제 종가</span><span><i class="kmiss"></i>90% 범위 밖</span></div>')

    body = (f'<section class="card"><h2>요약 <span class="h-sub">1개월·6개월 예측이 같은 날짜를 평가한 경우 한 번만 셈</span></h2><div class="tiles five">{tiles}</div>{caution}</section>'
            f'{_dates_section(by_date(track.evaluations, track.market))}'
            f'<section class="card"><h2>예측 기간 × 체크포인트별 <span class="h-sub">1개월·6개월 예측의 1주 평가가 겹치지 않게 나눠 봄</span></h2>{btable}</section>'
            '<section class="card"><h2>PIT 분포 <span class="h-sub">실제 주가가 예측 분포의 어디쯤 왔는지 (0 = 최하단, 1 = 최상단)</span></h2>'
            f'{_pit_svg(uniq["pit"].to_numpy())}'
            '<p class="note">점선 = 고르게 맞을 때의 칸당 건수. 잘 보정된 예측이면 막대 높이가 점선 근처에 고르게 모입니다. 오른쪽에 몰리면 실제가 예측보다 높게, '
            '왼쪽이면 낮게, 양 끝에 몰리면 범위가 너무 좁았다는 뜻입니다.</p></section>'
            f'<section class="card"><h2>종목별 예측 vs 실제 <span class="h-sub">{e(first_cp)} 뒤 범위 (막대를 가리키면 상세)</span></h2>'
            f'{key}<div class="grid-sm">{"".join(cards)}</div></section>'
            f'<section class="card"><h2>종목별 요약</h2>{stable}</section>')
    return _page(head + body)


def _page(body: str) -> str:
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>실전 성과</title>
<style>{REPORT_CSS}{DASH_CSS}{TRACK_CSS}</style>
</head>
<body>
<main class="wrap">
{body}
<footer class="foot">{e(DISCLAIMER)}</footer>
</main>
</body>
</html>
"""
