import pandas as pd

from stk import nyse
from stk.data import parse_yahoo_chart


def _ny(x):
    return int(pd.Timestamp(x, tz="America/New_York").timestamp())


def _payload(bars, meta_time, period=None):
    ts = [_ny(d + " 09:30") for d in bars]
    n = len(bars)
    meta = {"exchangeTimezoneName": "America/New_York", "regularMarketTime": meta_time, "regularMarketPrice": 101.5,
            "regularMarketDayHigh": 102.0, "regularMarketDayLow": 100.5, "regularMarketVolume": 1_000_000}
    if period:
        meta["currentTradingPeriod"] = {"regular": {"start": _ny(period[0]), "end": _ny(period[1])}}
    close = [100.0 + i for i in range(n)]
    return {"chart": {"result": [{
        "meta": meta, "timestamp": ts,
        "indicators": {"quote": [{"open": close, "high": close, "low": close, "close": close, "volume": [5] * n}],
                       "adjclose": [{"adjclose": close}]}}]}}


def test_nyse_calendar_new_year_saturday_and_thanksgiving():
    # 신정이 토요일이면 전날 12/31 은 개장 (NYSE 규칙), 일요일이면 다음 날 월요일 휴장
    assert nyse.is_trading_day("2021-12-31") and nyse.is_trading_day("2027-12-31")
    assert not nyse.is_trading_day("2023-01-02")          # 1/1 일요일 → 1/2 월요일 휴장
    assert nyse.is_trading_day("2028-01-03")              # 1/1 토요일 → 대체 휴장 없음
    assert not nyse.is_trading_day("2026-11-26") and nyse.is_trading_day("2026-11-27")
    assert not nyse.is_trading_day("2027-07-05")          # 7/4 일요일 → 월요일 휴장
    assert not nyse.is_trading_day("2026-07-03")          # 7/4 토요일 → 금요일 휴장
    days = nyse.future_trading_days(pd.Timestamp("2027-12-30"), 3)
    assert [d.strftime("%Y-%m-%d") for d in days] == ["2027-12-31", "2028-01-03", "2028-01-04"]
    assert nyse.sessions_between("2026-11-25", "2026-11-27") == 1
    assert nyse.sessions_between("2026-11-24", "2026-11-27") == 2
    assert nyse.sessions_between("2026-11-13", "2026-11-16") == 1


def test_forecast_dates_skip_holidays():
    from stk.forecast import future_trading_days
    days = future_trading_days(pd.Timestamp("2026-11-25"), 3)
    assert [d.strftime("%Y-%m-%d") for d in days] == ["2026-11-27", "2026-11-30", "2026-12-01"]


def test_meta_patch_across_holiday_but_not_across_missing_session():
    period = ("2026-11-27 09:30", "2026-11-27 13:00")
    # 11-25 다음 거래일은 11-27 (11-26 휴장) → 조기 폐장 후 meta 로 채움
    f = parse_yahoo_chart(_payload(["2026-11-24", "2026-11-25"], _ny("2026-11-27 13:00"), period), "SPY")
    assert f.index[-1] == pd.Timestamp("2026-11-27") and f["close"].iloc[-1] == 101.5
    # 11-25 일봉까지 빠져 있으면(11-24 다음이 11-27 이 아님) 채우지 않음
    f = parse_yahoo_chart(_payload(["2026-11-23", "2026-11-24"], _ny("2026-11-27 13:00"), period), "SPY")
    assert f.index[-1] == pd.Timestamp("2026-11-24") and len(f) == 2
    # 금요일 → 월요일은 그대로 채움
    f = parse_yahoo_chart(_payload(["2026-11-12", "2026-11-13"], _ny("2026-11-16 16:00")), "SPY")
    assert f.index[-1] == pd.Timestamp("2026-11-16")
    # 휴장일(11-26) 당일에는 meta 시각이 11-25 그대로 → 아무것도 추가하지 않음
    f = parse_yahoo_chart(_payload(["2026-11-24", "2026-11-25"], _ny("2026-11-25 16:00")), "SPY")
    assert f.index[-1] == pd.Timestamp("2026-11-25") and len(f) == 2


# ---------------------------------------------------------------- 단순 기준 대비 점수 · 날짜별 적중률
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from stk.backtest import crps_normal, walk_forward  # noqa: E402
from stk.forecast import LOG_QUANTILES  # noqa: E402
from stk.track_page import render_track_page  # noqa: E402
from stk.tracking import (  # noqa: E402
    SKILL_MIN_DATES,
    by_date,
    evaluate,
    naive_log_quantiles,
    naive_vol,
    newey_west_t,
    quantile_score,
    render_track,
    skill_verdict,
)
from tests.conftest import make_prices  # noqa: E402


def test_quantile_score_basics_and_close_to_crps():
    lv = np.asarray(LOG_QUANTILES)
    q = np.array([math.sqrt(2) * 0.1 * _erfinv(2 * t - 1) for t in lv])      # N(0, 0.1) 분위
    assert quantile_score(lv, q, 0.0) < quantile_score(lv, q, 0.2) < quantile_score(lv, q, 0.4)
    assert quantile_score(lv, q, 0.15) == pytest.approx(quantile_score(lv, q, -0.15))   # 대칭
    ys = np.random.default_rng(0).normal(0, 0.1, 4000)
    ratio = np.mean([quantile_score(lv, q, y) for y in ys]) / np.mean([crps_normal(0, 0.1, y) for y in ys])
    assert 1.0 < ratio < 1.08          # 19개 분위 근사 ≈ CRPS × 1.04
    wide = q * 1.5                     # 진짜 분포보다 넓게 예측하면 평균 점수가 나빠짐 (적정 점수 규칙)
    assert np.mean([quantile_score(lv, wide, y) for y in ys]) > np.mean([quantile_score(lv, q, y) for y in ys])


def _erfinv(x: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf((x + 1) / 2) / math.sqrt(2)


def test_naive_log_quantiles_are_zero_drift_normal():
    q = naive_log_quantiles(LOG_QUANTILES, 0.3, 252)
    assert q[9] == pytest.approx(-0.5 * 0.3**2)                    # 중앙값 = −½σ² (기대수익률 0)
    assert q[-1] - q[9] == pytest.approx(0.3 * 1.6448536, rel=1e-6)
    assert naive_log_quantiles(LOG_QUANTILES, 0.3, 63)[-1] == pytest.approx(
        -0.5 * 0.15**2 + 0.15 * 1.6448536, rel=1e-6)                 # √(63/252) = 0.5


def test_naive_vol_needs_three_years_and_uses_five():
    short = make_prices(n=600)["adj_close"]
    assert naive_vol(short, short.index[-1]) is None
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.normal(0, 0.03, 500), rng.normal(0, 0.01, 1260)])   # 오래된 고변동 구간은 5년 밖
    s = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2015-01-01", periods=len(r)))
    v = naive_vol(s, s.index[-1])
    assert v == pytest.approx(np.std(r[-1260:], ddof=1) * math.sqrt(252), rel=1e-9)
    assert naive_vol(s, s.index[1000]) > v                           # 기준일 이후 데이터는 쓰지 않음


def test_newey_west_t_and_verdict_rule():
    x = np.random.default_rng(2).normal(0.1, 1.0, 400)
    plain = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    assert newey_west_t(x, 0) == pytest.approx(plain)
    ar = np.convolve(np.random.default_rng(3).normal(0.1, 1, 404), np.ones(5) / 5, mode="valid")   # 겹치는 창 → 자기상관
    assert abs(newey_west_t(ar, 4)) < abs(newey_west_t(ar, 0))
    assert math.isnan(newey_west_t(np.ones(3), 4))

    def ev_for(diffs):
        dates = pd.bdate_range("2026-01-05", periods=len(diffs)).strftime("%Y-%m-%d")
        rows = [{"symbol": "AAA", "as_of": d, "date": d, "horizon": 21, "checkpoint": "1주", "qs": 1.0, "qs_naive": 1.0 + dlt}
                for d, dlt in zip(dates, diffs)]
        return pd.DataFrame(rows)
    v = skill_verdict(ev_for([0.1] * 30))
    assert v["verdict"] == "wait" and v["label"] == f"판단 보류 (평가 날짜 30/{SKILL_MIN_DATES}일)" and v["skill"] > 0
    rng = np.random.default_rng(4)
    assert skill_verdict(ev_for(0.2 + rng.normal(0, 0.1, 80)))["verdict"] == "better"
    assert skill_verdict(ev_for(-0.2 + rng.normal(0, 0.1, 80)))["verdict"] == "worse"
    assert skill_verdict(ev_for(rng.normal(0, 0.1, 80) * np.tile([1, -1], 40)))["verdict"] == "unclear"
    assert skill_verdict(pd.DataFrame())["verdict"] == "none"


def _rec(sym, as_of, price, cp, q_mult, vol=0.3, label="1주", day=5, horizon=21):
    return {"id": f"{sym}|{as_of}|{horizon}|ensemble", "symbol": sym, "as_of": as_of, "price": price, "horizon": horizon,
            "model": "ensemble", "prob_up": 0.5, "vol_long": vol, "quantile_levels": list(LOG_QUANTILES),
            "checkpoints": [{"label": label, "day": day, "date": cp, "q": [price * m for m in q_mult]}]}


def _loader(extra=None, spy=True):
    idx = pd.bdate_range("2026-10-01", "2026-11-20")
    data = {"AAA": pd.Series(np.linspace(100, 110, len(idx)), index=idx),
            "BBB": pd.Series(np.linspace(100, 90, len(idx)), index=idx)}
    if spy:
        data["SPY"] = pd.Series(np.linspace(500, 525, len(idx)), index=idx)
    data.update(extra or {})

    def load(sym):
        if sym not in data:
            raise KeyError(sym)
        return data[sym]
    return load


def test_evaluate_scores_against_naive_and_groups_by_date():
    naive = list(np.exp(naive_log_quantiles(LOG_QUANTILES, 0.3, 5)))
    load = _loader()
    real_aaa = load("AAA").loc["2026-11-09"] / load("AAA").loc["2026-11-02"]
    tight = list(real_aaa * np.exp(np.linspace(-0.002, 0.002, 19)))   # 실제값 바로 둘레의 좁은 분포
    recs = [_rec("AAA", "2026-11-02", 100.0, "2026-11-09", naive), _rec("BBB", "2026-11-02", 100.0, "2026-11-09", naive),
            _rec("AAA", "2026-11-03", 100.0, "2026-11-10", tight), _rec("AAA", "2026-11-13", 100.0, "2026-11-30", naive)]
    tr = evaluate(recs, load)
    ev = tr.evaluations
    same = ev[ev["as_of"] == "2026-11-02"]
    assert np.allclose(same["qs"], same["qs_naive"])                   # 같은 분포면 같은 점수
    better = ev[ev["as_of"] == "2026-11-03"].iloc[0]
    assert better["qs"] < better["qs_naive"]
    assert tr.summary["skill"] > 0 and tr.summary["skill_check"]["verdict"] == "wait"
    assert tr.summary["skill_check"]["dates"] == 2 and len(tr.pending) == 1
    bd = by_date(ev, tr.market)
    assert list(bd["date"]) == ["2026-11-09", "2026-11-10"]
    row = bd.iloc[0]
    assert row["n"] == 2 and row[["below", "low", "in50", "high", "above"]].sum() == 2
    assert row["skill"] == pytest.approx(0.0, abs=1e-12)
    spy = load("SPY")
    assert row["market"] == pytest.approx(spy.loc["2026-11-09"] / spy.loc["2026-11-02"] - 1)
    # 시장 지수를 못 불러와도 평가는 그대로, 시장 열만 비움
    tr2 = evaluate(recs, _loader(spy=False))
    assert tr2.market is None and by_date(tr2.evaluations, tr2.market)["market"].isna().all()
    assert tr2.summary["coverage50"] == tr.summary["coverage50"]
    # 기록에 vol_long 이 없으면(예전 기록) 기준일까지의 시세로 계산 — 3년치가 안 되면 단순 기준 점수 없음
    old = dict(recs[0])
    old.pop("vol_long")
    assert evaluate([old], load).evaluations["qs_naive"].isna().all()
    text = render_track(tr, Path("f.jsonl"))
    assert "날짜별 (최근 15개)" in text and "단순 기준 대비 (1주 분위 점수)" in text
    page = render_track_page(tr)
    assert 'class="dt"' in page and "날짜별 — 어디에 떨어졌나" in page and "표로 보기" in page
    assert "단순 기준 대비 (1주)" in page and "판단 보류" in page and "같은 기간 SPY 수익률" in page
    assert 'class="dt"' in render_track_page(tr2)                     # 시장 열이 비어도 그려짐


def test_by_date_keeps_checkpoints_apart():
    naive = list(np.exp(naive_log_quantiles(LOG_QUANTILES, 0.3, 5)))
    recs = [_rec("AAA", "2026-10-09", 100.0, "2026-11-09", naive, label="1개월", day=21, horizon=126),
            _rec("AAA", "2026-11-02", 100.0, "2026-11-09", naive),
            _rec("BBB", "2026-11-02", 100.0, "2026-11-09", naive)]
    bd = by_date(evaluate(recs, _loader()).evaluations)
    assert len(bd) == 2 and set(bd["checkpoint"]) == {"1주", "1개월"}
    assert bd.set_index("checkpoint").loc["1주", "n"] == 2
    assert by_date(pd.DataFrame()).empty


def test_backtest_checkpoint_scoring():
    px = make_prices(n=700, seed=5)
    bt = walk_forward(px, "SYN", horizon=21, step=21, years=0.35, n_paths=200, use_market=False, model="scenario",
                      checkpoint=5)
    r = bt.records
    assert len(r) >= 3 and (r["cp_day"] == 5).all()
    p = px["adj_close"]
    i = p.index.get_loc(r["date"].iloc[0])
    assert r["cp_date"].iloc[0] == p.index[i + 5]
    assert r["cp_realized_return"].iloc[0] == pytest.approx(p.iloc[i + 5] / p.iloc[i] - 1)
    for c in ("qs", "qs_naive", "cp_qs", "cp_qs_naive", "cp_pit"):
        assert np.isfinite(r[c]).all(), c
    assert ((r["cp_lo90"] <= r["cp_lo50"]) & (r["cp_lo50"] <= r["cp_hi50"]) & (r["cp_hi50"] <= r["cp_hi90"])).all()
    assert r["cp_in50"].dtype == bool
    with pytest.raises(ValueError, match="체크포인트"):
        walk_forward(px, "SYN", horizon=21, step=21, years=0.1, n_paths=100, use_market=False, model="scenario", checkpoint=7)


def test_latest_json_track_is_strict_json(tmp_path, monkeypatch):
    from stk import publish as pub
    from tests.test_v05 import _fake_watch

    data = {"AAA": make_prices(seed=1), "BBB": make_prices(seed=2)}
    _fake_watch(monkeypatch, data)
    site = tmp_path / "site"
    pub.publish_site(["AAA", "BBB"], site, [21], {"n_paths": 200}, site / "data" / "f.jsonl", lambda s: data[s], jobs=1)

    def bad(x):
        raise ValueError(x)
    status = json.loads((site / "data" / "latest.json").read_text(encoding="utf-8"), parse_constant=bad)
    assert "track" in status and "market" in status
    tr = pub._track_status(evaluate([_rec("AAA", "2026-11-02", 100.0, "2026-11-09", [1.0] * 19)], _loader()))
    assert json.loads(json.dumps(tr), parse_constant=bad)["dates"] == 1


# ---------------------------------------------------------------- 시장 하락 직후 주의 (docs/band_study.md)
def _selloff_market(ret21: float | None):
    from dataclasses import replace

    from stk.market import market_context
    from tests.test_market_regime import _market

    spy, vix, vix3m = _market(25.0, 22.0)
    return replace(market_context(spy, vix, vix3m), spy_ret_21d=ret21)


def test_market_context_spy_ret_21d_is_point_in_time():
    from stk.market import market_context
    from tests.test_market_regime import _market

    spy, vix, vix3m = _market(25.0, 22.0)
    px = spy["adj_close"]
    assert market_context(spy, vix, vix3m).spy_ret_21d == pytest.approx(px.iloc[-1] / px.iloc[-22] - 1)
    cut = spy.index[1000]
    assert market_context(spy, vix, vix3m, as_of=cut).spy_ret_21d == pytest.approx(px.iloc[1000] / px.iloc[979] - 1)


def test_selloff_caution_threshold_and_wording():
    from stk.market import SELLOFF_STUDY, selloff_caution

    assert selloff_caution(None) is None
    assert selloff_caution(_selloff_market(None)) is None
    assert selloff_caution(_selloff_market(-0.049)) is None
    assert selloff_caution(_selloff_market(float("nan"))) is None
    msg = selloff_caution(_selloff_market(-0.0688))
    assert msg is not None and selloff_caution(_selloff_market(-0.05)) is not None
    assert "-6.9%" in msg and "1주" in msg and "50% 범위" in msg and "1개월 예측" in msg
    assert f"하락기 {SELLOFF_STUDY['episodes']}번" in msg and f"해당 거래일 {SELLOFF_STUDY['days']}일" in msg
    assert "39%" in msg and "그 밖의 시기 50%" in msg and "벗어날 가능성" in msg
    # 사전 기준에 걸린 것은 50% 범위뿐 — 90% 범위·방향(반등)은 말하지 않음
    assert "90%" not in msg and "반등" not in msg and "오를" not in msg


def test_selloff_caution_on_pages_but_not_in_alerts_or_data_warnings(tmp_path, monkeypatch, prices, bench):
    from stk import publish as pub
    from stk.forecast import run_forecast
    from stk.html_report import render_html
    from stk.market import BAND_STUDY_URL
    from stk.report import render_markdown, render_text
    from tests.test_v05 import _fake_watch

    calm, drop = _selloff_market(0.01), _selloff_market(-0.07)
    fc_calm = run_forecast(prices, "SYN", horizon=21, n_paths=300, benchmark=bench, market=calm)
    fc_drop = run_forecast(prices, "SYN", horizon=21, n_paths=300, benchmark=bench, market=drop)
    assert fc_drop.data_warnings == fc_calm.data_warnings          # 종목 데이터 경고와 섞지 않음
    assert BAND_STUDY_URL not in render_html(fc_calm, prices) and "시장 하락 직후" not in render_text(fc_calm)
    page = render_html(fc_drop, prices)
    assert page.count("시장 하락 직후") == 1 and BAND_STUDY_URL in page
    assert "시장 하락 직후" in render_text(fc_drop) and "시장 하락 직후" in render_markdown(fc_drop)

    data = {"AAA": make_prices(seed=1), "BBB": make_prices(seed=2)}
    _fake_watch(monkeypatch, data)
    site = tmp_path / "site"
    res = pub.publish_site(["AAA", "BBB"], site, [21, 63], {"n_paths": 200, "market": drop}, site / "data" / "f.jsonl",
                           lambda s: data[s], jobs=1)
    assert not any("하락 직후" in a for a in pub.build_alerts(res.runs))   # 알림(종목별)으로 보내지 않음
    assert all("하락 직후" not in w for r in res.runs for it in r.ok for w in it.forecast.data_warnings)
    for f in ("index.html", "latest/1m/index.html", "latest/3m/index.html"):
        assert (site / f).read_text(encoding="utf-8").count("시장 하락 직후") == 1, f
    readme = (site / "README.md").read_text(encoding="utf-8")
    assert readme.count("시장 하락 직후") == 1                      # 기간별 요약마다 반복하지 않음
    assert "시장 하락 직후" in (site / "latest/1m/summary.md").read_text(encoding="utf-8")
    status = json.loads((site / "data" / "latest.json").read_text(encoding="utf-8"))
    assert status["market"]["selloff_caution"] is True and status["market"]["spy_ret_21d"] == pytest.approx(-0.07)
    assert status["data_warnings"] == []

    pub.publish_site(["AAA", "BBB"], site, [21], {"n_paths": 200, "market": calm}, site / "data" / "f.jsonl",
                     lambda s: data[s], jobs=1)
    assert "시장 하락 직후" not in (site / "index.html").read_text(encoding="utf-8")
    assert json.loads((site / "data" / "latest.json").read_text(encoding="utf-8"))["market"]["selloff_caution"] is False


def test_band_study_doc_exists_for_public_links():
    """첫 화면 주의 문구의 '근거'·실전 성과 페이지의 '점검 문서' 링크가 가리키는 문서 (기본 브랜치에 있어야 함)."""
    from stk.market import BAND_STUDY_URL

    root = Path(__file__).resolve().parents[1]
    assert BAND_STUDY_URL.endswith("/docs/band_study.md")
    doc = (root / "docs" / "band_study.md").read_text(encoding="utf-8")
    assert "결과를 보기 전에 정한 기준" in doc and "직전 21일 SPY ≤ −5%" in doc
