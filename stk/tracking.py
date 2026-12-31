"""예측 기록과 실전 성과 추적.

예측할 때마다 체크포인트(1주·1개월·3개월…)별 예측 분포(5~95% 분위)를 JSONL 파일에 남기고,
`python -m stk track` 으로 날짜가 지난 체크포인트를 실제 주가와 비교합니다.

수정주가는 배당이 생길 때마다 과거 값 전체가 다시 조정되므로, 실제 수익률은
'현재 시점의 수정주가 시계열'에서 기준일 대비 비율로 계산하고 예측도 수익률(배수)로 비교합니다.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import __version__
from .analysis import TRADING_DAYS
from .forecast import LOG_QUANTILES, Forecast

DEFAULT_LOG = Path.home() / ".local" / "share" / "stk" / "forecasts.jsonl"
MARKET_SYMBOL = "SPY"     # 날짜별 적중률 옆에 보여 줄 시장 지수
NAIVE_YEARS = 5           # 단순 기준의 변동성: 기준일까지 최근 5년 일간 로그수익률 (백테스트의 기준과 같음)
# 실전 판정 규칙 — 결과를 보기 전에 정함 (docs/band_study.md). 1주 체크포인트만, 평가 날짜 60일 이상,
# 날짜별 점수 차이의 Newey–West t (매일 예측한 1주 창은 최대 4거래일 겹침 → 지연 4).
SKILL_CHECKPOINT = "1주"
SKILL_MIN_DATES = 60
SKILL_NW_LAG = 4


def log_path(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    env = os.environ.get("STK_LOG")
    return Path(env) if env else DEFAULT_LOG


def forecast_record(fc: Forecast) -> dict:
    as_of = fc.stats.last_date.strftime("%Y-%m-%d")
    return {
        "id": f"{fc.symbol}|{as_of}|{fc.horizon}|{fc.model}",
        "symbol": fc.symbol,
        "as_of": as_of,
        "created": datetime.now().isoformat(timespec="seconds"),
        "version": __version__,
        "price": fc.s0,
        "horizon": fc.horizon,
        "model": fc.model,
        "regime_weight": fc.regime_weight,
        "trend": fc.trend_tilt,
        "prob_up": fc.mix_prob_up,
        "expected_return": fc.mix_expected_price / fc.s0 - 1,
        "outlook": fc.outlook.label,
        "direction": fc.outlook.direction,
        "regime": (fc.regime.state.names[fc.regime.state.current_regime] if fc.regime is not None else None),
        "regime_prob": (float(fc.regime.state.current.max()) if fc.regime is not None else None),
        "var95": fc.risk.var95 if fc.risk is not None else None,
        "vol_long": fc.stats.vol_long,   # 단순 기준(기대수익률 0, 5년 변동성) 점수 계산용
        "quantile_levels": list(LOG_QUANTILES),
        "checkpoints": [
            {"label": lbl, "day": d, "date": fc.dates[d].strftime("%Y-%m-%d"), "q": fc.cp_quantiles.get(d, [])}
            for lbl, d in fc.checkpoints
        ],
    }


def append_log(fc: Forecast, path: str | Path | None = None) -> Path:
    """기록을 추가합니다. 같은 종목·기준일·기간·모델 기록이 있으면 교체합니다."""
    p = log_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = forecast_record(fc)
    records = [r for r in load_log(p) if r.get("id") != rec["id"]]
    records.append(rec)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(p)
    return p


def load_log(path: str | Path | None = None) -> list[dict]:
    p = log_path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _pit(levels: list[float], qs_ret: np.ndarray, realized: float) -> float:
    """5~95% 분위로 근사한 예측 CDF 에서 실제값의 위치 (구간 밖은 2.5%/97.5%로 둠)."""
    if realized <= qs_ret[0]:
        return 0.025
    if realized >= qs_ret[-1]:
        return 0.975
    return float(np.interp(realized, qs_ret, levels))


def quantile_score(levels, q_log, y: float) -> float:
    """분위 점수 = 2 × 평균 분위 손실(pinball). 5~95% 19개 분위로 근사한 CRPS 이며 낮을수록 좋습니다.
    q_log·y 는 로그수익률. 모델과 단순 기준을 같은 분위·같은 공식으로 채점해야 비교가 공정합니다."""
    lv = np.asarray(levels, dtype=float)
    u = float(y) - np.asarray(q_log, dtype=float)
    return float(2.0 * np.mean(u * (lv - (u < 0))))


def naive_log_quantiles(levels, vol_long: float, days: int) -> np.ndarray:
    """단순 기준: 기대수익률 0(로그 평균 −½σ²), 장기 변동성의 정규분포 — 그 분위(로그수익률)."""
    s = float(vol_long) * math.sqrt(max(int(days), 1) / TRADING_DAYS)
    nd = NormalDist()
    return np.array([-0.5 * s * s + s * nd.inv_cdf(float(t)) for t in levels])


def naive_vol(series: pd.Series, as_of) -> float | None:
    """as_of 까지 최근 5년 일간 로그수익률의 연율 변동성. 3년치가 안 되면 None (기준이 달라지므로 채점 안 함)."""
    h = series.loc[:pd.Timestamp(as_of)]
    r = np.log(h).diff().dropna().iloc[-NAIVE_YEARS * TRADING_DAYS:]
    if len(r) < 3 * TRADING_DAYS:
        return None
    v = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))
    return v if math.isfinite(v) and v > 0 else None


def newey_west_t(x: np.ndarray, lag: int) -> float:
    """평균이 0 인지에 대한 t 값 (자기상관을 Newey–West 로 보정). 표본이 너무 적으면 nan."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < max(lag + 2, 3):
        return float("nan")
    d = x - x.mean()
    var = float(d @ d) / n
    for k in range(1, lag + 1):
        var += 2.0 * (1.0 - k / (lag + 1)) * float(d[k:] @ d[:-k]) / n
    if var <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(var / n))


def skill_of(g: pd.DataFrame) -> float:
    """1 − 모델 점수 / 단순 기준 점수 (양수 = 모델이 나음). 둘 다 있는 행만."""
    if g is None or g.empty or "qs" not in g:
        return float("nan")
    ok = g[["qs", "qs_naive"]].dropna()
    den = float(ok["qs_naive"].sum())
    return 1.0 - float(ok["qs"].sum()) / den if len(ok) and den > 0 else float("nan")


def skill_verdict(ev: pd.DataFrame) -> dict:
    """실전 판정 (사전 규칙): 1주 체크포인트, 평가 날짜 60일 이상일 때만 Newey–West t 로 판단."""
    out = {"checkpoint": SKILL_CHECKPOINT, "min_dates": SKILL_MIN_DATES, "skill": float("nan"), "dates": 0,
           "n": 0, "t": float("nan"), "verdict": "none", "label": "평가 대기"}
    if ev is None or ev.empty or "qs" not in ev:
        return out
    g = unique_evaluations(ev)
    g = g[(g["checkpoint"] == SKILL_CHECKPOINT)].dropna(subset=["qs", "qs_naive"])
    if g.empty:
        return out
    per_date = (g["qs_naive"] - g["qs"]).groupby(g["date"]).mean().sort_index()
    out.update(skill=skill_of(g), dates=int(len(per_date)), n=int(len(g)))
    if len(per_date) < SKILL_MIN_DATES:
        out.update(verdict="wait", label=f"판단 보류 (평가 날짜 {len(per_date)}/{SKILL_MIN_DATES}일)")
        return out
    t = newey_west_t(per_date.to_numpy(), SKILL_NW_LAG)
    out["t"] = t
    if t == t and t >= 2:
        out.update(verdict="better", label=f"단순 기준보다 나음 (t={t:.1f})")
    elif t == t and t <= -2:
        out.update(verdict="worse", label=f"단순 기준보다 못함 (t={t:.1f})")
    else:
        out.update(verdict="unclear", label=f"차이 불분명 (t={t:.1f})")
    return out


@dataclass
class TrackResult:
    evaluations: pd.DataFrame   # 체크포인트 평가 행
    pending: pd.DataFrame       # 아직 날짜가 오지 않은 기록
    summary: dict
    prices: dict = field(default_factory=dict)   # 종목 → 실제 수정주가 (차트용)
    market: pd.Series | None = None              # 시장 지수(SPY) 수정주가 — 날짜별 적중률 옆 비교용 (실패하면 None)


def _load_series(price_loader, sym: str) -> pd.Series | None:
    try:
        px = price_loader(sym)
        s = (px["adj_close"] if hasattr(px, "columns") else px).astype(float).dropna()
        return s if len(s) else None
    except Exception:  # noqa: BLE001 - 데이터 실패는 해당 종목만 건너뜀
        return None


def evaluate(records: list[dict], price_loader, market_symbol: str | None = MARKET_SYMBOL) -> TrackResult:
    """price_loader(symbol) → 수정주가 DataFrame/Series (현재 시점 기준).
    market_symbol: 날짜별 적중률 옆에 보여 줄 시장 지수 (불러오지 못하면 그 열만 빠짐)."""
    rows, pending = [], []
    cache: dict[str, pd.Series | None] = {}
    vols: dict[tuple[str, str], float | None] = {}
    for rec in records:
        sym = rec["symbol"]
        if sym not in cache:
            cache[sym] = _load_series(price_loader, sym)
        series = cache[sym]
        if series is None or series.empty:
            continue
        as_of = pd.Timestamp(rec["as_of"])
        base = series.loc[:as_of]
        if base.empty:
            continue
        base_price = float(base.iloc[-1])
        last_date = series.index[-1]
        levels = rec.get("quantile_levels", list(LOG_QUANTILES))
        vol = rec.get("vol_long")
        if not (isinstance(vol, (int, float)) and math.isfinite(vol) and vol > 0):
            key = (sym, rec["as_of"])
            if key not in vols:
                vols[key] = naive_vol(series, as_of)
            vol = vols[key]
        for cp in rec["checkpoints"]:
            cp_date = pd.Timestamp(cp["date"])
            if cp_date > last_date or not cp.get("q"):
                pending.append({"symbol": sym, "as_of": rec["as_of"], "horizon": rec["horizon"],
                                "checkpoint": cp["label"], "date": cp["date"]})
                continue
            realized = float(series.loc[:cp_date].iloc[-1]) / base_price  # 실제 수익 배수
            q = np.asarray(cp["q"], dtype=float) / float(rec["price"])     # 예측 수익 배수
            lv = np.asarray(levels)
            i05, i25, i75, i95 = (int(np.argmin(np.abs(lv - x))) for x in (0.05, 0.25, 0.75, 0.95))
            i50 = int(np.argmin(np.abs(lv - 0.5)))
            final = cp["day"] == rec["horizon"]
            y = math.log(realized)
            qs = quantile_score(lv, np.log(q), y) if np.all(q > 0) else float("nan")
            qs_naive = (quantile_score(lv, naive_log_quantiles(lv, vol, cp["day"]), y)
                        if vol is not None and qs == qs else float("nan"))
            rows.append({
                "symbol": sym,
                "as_of": rec["as_of"],
                "horizon": rec["horizon"],
                "model": rec.get("model", ""),
                "checkpoint": cp["label"],
                "date": cp["date"],
                "final": final,
                "realized_return": realized - 1,
                "median_return": q[i50] - 1,
                "lo90": q[i05] - 1, "lo50": q[i25] - 1, "hi50": q[i75] - 1, "hi90": q[i95] - 1,
                "base_price": base_price,
                "in50": bool(q[i25] <= realized <= q[i75]),
                "in90": bool(q[i05] <= realized <= q[i95]),
                "pit": _pit(levels, q, realized),
                "prob_up": rec.get("prob_up") if final else None,
                "hit": (bool((rec["prob_up"] > 0.5) == (realized > 1)) if final and rec.get("prob_up") != 0.5 else None),
                "qs": qs,
                "qs_naive": qs_naive,
            })
    ev = pd.DataFrame(rows)
    pend = pd.DataFrame(pending)
    summary = {"records": len(records), "evaluated": int(len(ev)), "pending": int(len(pend))}
    market = None
    if len(ev):
        finals = ev[ev["final"]]
        uniq = unique_evaluations(ev)
        summary.update({
            "coverage50": float(uniq["in50"].mean()),
            "coverage90": float(uniq["in90"].mean()),
            "mean_pit": float(uniq["pit"].mean()),
            "unique": int(len(uniq)),
            "final_n": int(len(finals)),
            "target_dates": int(ev["date"].nunique()),
            "hit_rate": float(finals["hit"].dropna().mean()) if finals["hit"].notna().any() else float("nan"),
            "skill": skill_of(uniq),
            "skill_check": skill_verdict(ev),
        })
        if market_symbol:
            market = cache.get(market_symbol) if market_symbol in cache else _load_series(price_loader, market_symbol)
    return TrackResult(ev, pend, summary, {k: v for k, v in cache.items() if v is not None}, market)


def unique_evaluations(ev: pd.DataFrame) -> pd.DataFrame:
    """같은 종목·기준일·평가 날짜를 여러 기간(1개월·6개월)으로 예측했다면 가장 짧은 기간 것 하나만 남깁니다.
    두 예측의 '1주 뒤' 분포는 거의 같아서, 둘 다 세면 표본이 두 배로 부풀어 보입니다."""
    if ev is None or ev.empty:
        return ev
    return ev.sort_values("horizon", kind="stable").drop_duplicates(["symbol", "as_of", "date"]).sort_index()


def breakdown(ev: pd.DataFrame) -> pd.DataFrame:
    """예측 기간 × 체크포인트별 성과. 같은 날 같은 종목을 여러 기간으로 예측하면 1주 체크포인트가
    겹치므로, 합계 하나보다 이 표가 정직합니다. dates = 서로 다른 평가 날짜 수(실질 표본 크기에 가까움)."""
    if ev is None or ev.empty:
        return pd.DataFrame()
    rows = []
    for (h, day_label), g in ev.groupby(["horizon", "checkpoint"], sort=False):
        hits = g["hit"].dropna() if "hit" in g else pd.Series(dtype=float)
        rows.append({
            "horizon": int(h), "checkpoint": day_label, "n": int(len(g)), "dates": int(g["date"].nunique()),
            "cov50": float(g["in50"].mean()), "cov90": float(g["in90"].mean()), "pit": float(g["pit"].mean()),
            "skill": skill_of(g),
            "hit": float(hits.astype(float).mean()) if len(hits) else float("nan"),
            "_order": float(g["date"].map(pd.Timestamp).sub(g["as_of"].map(pd.Timestamp)).dt.days.median()),
        })
    return pd.DataFrame(rows).sort_values(["horizon", "_order"]).drop(columns="_order").reset_index(drop=True)


def market_return(market: pd.Series | None, start, end) -> float:
    """시장 지수의 start → end 수익률 (각 날짜 이전 마지막 종가 기준). 데이터가 4일 넘게 비면 nan."""
    if market is None or len(market) == 0:
        return float("nan")
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    pa, pb = market.loc[:a], market.loc[:b]
    if pa.empty or pb.empty or (a - pa.index[-1]).days > 4 or (b - pb.index[-1]).days > 4:
        return float("nan")
    return float(pb.iloc[-1] / pa.iloc[-1] - 1)


def by_date(ev: pd.DataFrame, market: pd.Series | None = None) -> pd.DataFrame:
    """평가 날짜(체크포인트·기준일·날짜)별로 묶은 적중 현황. 같은 날 종목들은 시장과 함께 움직이므로
    실질 표본은 날짜 수에 가깝습니다. below/low/in50/high/above = 90% 아래 · 90~50% 사이(아래) · 50% 안 ·
    50~90% 사이(위) · 90% 위 건수, market = 같은 기간 시장 지수 수익률."""
    cols = ["checkpoint", "as_of", "date", "n", "in50", "in90", "cov50", "cov90", "pit",
            "below", "low", "high", "above", "skill", "market"]
    if ev is None or ev.empty:
        return pd.DataFrame(columns=cols)
    g = unique_evaluations(ev).copy()
    r = g["realized_return"]
    g["_below"] = r < g["lo90"]
    g["_low"] = (r >= g["lo90"]) & (r < g["lo50"])
    g["_high"] = (r > g["hi50"]) & (r <= g["hi90"])
    g["_above"] = r > g["hi90"]
    if "qs" in g:
        ok = g["qs"].notna() & g["qs_naive"].notna()
        g["_qs"], g["_qn"] = g["qs"].where(ok, 0.0), g["qs_naive"].where(ok, 0.0)
    else:
        g["_qs"] = g["_qn"] = 0.0
    out = g.groupby(["checkpoint", "as_of", "date"], sort=False).agg(
        n=("in50", "size"), in50=("in50", "sum"), in90=("in90", "sum"), pit=("pit", "mean"),
        below=("_below", "sum"), low=("_low", "sum"), high=("_high", "sum"), above=("_above", "sum"),
        _qs=("_qs", "sum"), _qn=("_qn", "sum")).reset_index()
    for c in ("n", "in50", "in90", "below", "low", "high", "above"):
        out[c] = out[c].astype(int)
    out["cov50"] = out["in50"] / out["n"]
    out["cov90"] = out["in90"] / out["n"]
    out["skill"] = np.where(out["_qn"] > 0, 1.0 - out["_qs"] / out["_qn"].where(out["_qn"] > 0, 1.0), np.nan)
    out["market"] = [market_return(market, a, d) for a, d in zip(out["as_of"], out["date"])]
    return out[cols].sort_values(["date", "checkpoint"], kind="stable").reset_index(drop=True)


def by_symbol(ev: pd.DataFrame) -> pd.DataFrame:
    if ev is None or ev.empty:
        return pd.DataFrame()
    g = ev.groupby("symbol")
    out = pd.DataFrame({
        "n": g.size(), "cov50": g["in50"].mean(), "cov90": g["in90"].mean(), "pit": g["pit"].mean(),
        "last": g["date"].max(),
    })
    return out.reset_index().sort_values("symbol").reset_index(drop=True)


def render_track(result: TrackResult, log_file: Path) -> str:
    from .report import _indent, pct, table

    s = result.summary
    out = ["═" * 78, "  예측 기록 실전 성과 추적", "═" * 78, f"기록 파일: {log_file}"]
    out.append(f"기록 {s['records']}건 · 평가된 체크포인트 {s['evaluated']}개 · 대기 중 {s['pending']}개")
    if s.get("unique") and s["unique"] != s["evaluated"]:
        out.append(f"요약 지표는 기간만 다른 같은 평가를 한 번씩 센 {s['unique']}개 기준입니다.")
    if not s["evaluated"]:
        out.append("")
        out.append("아직 날짜가 지난 체크포인트가 없습니다. 예측 후 1주 이상 지나면 평가할 수 있습니다.")
        return "\n".join(out)
    out.append("")
    rows = [
        ["50% 구간 적중률", pct(s["coverage50"], False), "50%"],
        ["90% 구간 적중률", pct(s["coverage90"], False), "90%"],
        ["평균 PIT", f"{s['mean_pit']:.2f}", "0.50"],
        ["방향 적중률 (만기 도달분)", pct(s["hit_rate"], False) if s["final_n"] else "-", f"{s['final_n']}건"],
    ]
    sc = s.get("skill_check") or {}
    if sc.get("n"):
        rows.append([f"단순 기준 대비 ({sc['checkpoint']} 분위 점수)", pct(sc["skill"]), f"> 0% · {sc['label']}"])
    out.append(_indent(table(["지표", "결과", "이상적 값 / 표본"], rows)))
    out.append(f"  서로 다른 평가 날짜 {s.get('target_dates', 0)}개 — 같은 날 여러 종목·기간을 함께 평가하므로 실질 표본은 이보다 작습니다.")
    out.append("")
    bd = breakdown(result.evaluations)
    if len(bd):
        rows = [[f"{r.horizon}일", r.checkpoint, str(r.n), str(r.dates), pct(r.cov50, False), pct(r.cov90, False),
                 f"{r.pit:.2f}", pct(r.skill), pct(r.hit, False) if r.hit == r.hit else "-"] for r in bd.itertuples()]
        out.append("  예측 기간 × 체크포인트별")
        out.append(_indent(table(["예측 기간", "체크포인트", "건수", "날짜 수", "50% 적중", "90% 적중", "평균 PIT", "기준 대비", "방향 적중"],
                                 rows, ["right", "left", "right", "right", "right", "right", "right", "right", "right"])))
        out.append("")
    bdt = by_date(result.evaluations, result.market)
    if len(bdt):
        rows = [[r.checkpoint, f"{r.as_of} → {r.date}", str(r.n), pct(r.cov50, False, 0), pct(r.cov90, False, 0),
                 str(r.below), str(r.above), pct(r.market) if r.market == r.market else "-"] for r in bdt.tail(15).itertuples()]
        out.append("  날짜별 (최근 15개)")
        out.append(_indent(table(["체크포인트", "기준일 → 평가 날짜", "종목 수", "50% 적중", "90% 적중", "90% 아래", "90% 위", "SPY"], rows,
                                 ["left", "left", "right", "right", "right", "right", "right", "right"])))
        out.append("  같은 날 평가한 종목들은 시장과 함께 움직이므로, 빗나감은 시장이 크게 움직인 날에 같은 방향으로 몰립니다.")
        out.append("")
    ev = result.evaluations.sort_values(["as_of", "symbol", "horizon", "date"]).tail(30)
    rows = [
        [r.symbol, r.as_of, f"{r.horizon}일", r.checkpoint, r.date, pct(r.realized_return), pct(r.median_return),
         "●" if r.in50 else "○", "●" if r.in90 else "○", f"{r.pit:.2f}"]
        for r in ev.itertuples()
    ]
    out.append("  최근 평가 (최대 30개, ● = 구간 안)")
    out.append(_indent(table(["종목", "기준일", "예측 기간", "체크포인트", "날짜", "실제 수익률", "예측 중앙값", "50%", "90%", "PIT"], rows,
                             ["left", "left", "right", "left", "left", "right", "right", "center", "center", "right"])))
    if s["evaluated"] < 30:
        out.append("")
        out.append("  ※ 표본이 적어 아직 통계적으로 의미 있는 평가는 아닙니다. 꾸준히 예측을 기록하면 신뢰도가 쌓입니다.")
    return "\n".join(out)
