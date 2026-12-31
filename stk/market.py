"""시장 환경(market context): VIX, VIX 기간구조, S&P500(SPY) 추세.

개별주의 위험은 '시장 전체 위험(베타 부분)' + '종목 고유 위험'으로 나눌 수 있습니다.
VIX는 옵션 시장이 예상하는 S&P500의 향후 30일 변동성이므로, 시장 부분의 변동성을
과거 데이터보다 앞서 반영합니다.

    σ_fwd² = β² · (VIX × 위험프리미엄 보정)² + σ_고유²

또한 VIX 수준(5년 백분위), 기간구조(VIX/VIX3M > 1 이면 단기 공포), SPY 낙폭으로
'시장 스트레스 점수'(−1 안정 ~ +1 공포)를 만들어, 스트레스가 높을수록
급락·조정 후 반등 같은 고변동 시나리오의 확률을 높입니다.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .analysis import TRADING_DAYS, analyze, annualized_vol, log_returns

# VIX(내재변동성)는 평균적으로 실현변동성보다 높게 형성됨 (변동성 위험 프리미엄)
VRP_RATIO_30D = 0.85
VRP_RATIO_3M = 0.88

STRESS_WEIGHTS = {"vix_rank": 0.5, "term": 0.3, "drawdown": 0.2}


@dataclass
class MarketContext:
    as_of: pd.Timestamp
    vix: float | None
    vix3m: float | None
    vix_rank: float | None        # 최근 5년 중 현재 VIX 백분위 (0~1)
    term_ratio: float | None      # VIX / VIX3M (1 초과 = 역전, 단기 공포)
    spy_vol_1y: float | None      # SPY 1년 실현변동성
    spy_trend_score: float | None
    spy_drawdown: float | None    # SPY 52주 고점 대비
    stress: float                 # −1(안정) ~ +1(공포)
    label: str
    components: dict
    spy_ret_21d: float | None = None   # SPY 최근 21거래일 수익률 (하락 직후 주의 표시용)

    def implied_market_vol(self, horizon_days: int) -> float | None:
        """기간에 맞는 시장 내재변동성(실현 기준으로 보정, 연율)."""
        if self.vix is None:
            return None
        short = self.vix / 100 * VRP_RATIO_30D
        if self.vix3m is None or horizon_days <= 21:
            return short
        long = self.vix3m / 100 * VRP_RATIO_3M
        w = min(1.0, (horizon_days - 21) / 42)
        return math.sqrt((1 - w) * short**2 + w * long**2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["as_of"] = self.as_of.strftime("%Y-%m-%d")
        return d


def _close(frame: pd.DataFrame | pd.Series | None, as_of: pd.Timestamp | None) -> pd.Series | None:
    if frame is None:
        return None
    s = frame["close"] if isinstance(frame, pd.DataFrame) else frame
    s = s.astype(float).dropna()
    if as_of is not None:
        s = s.loc[:as_of]
    return s if len(s) else None


def stress_label(stress: float) -> str:
    if stress >= 0.5:
        return "공포/위기"
    if stress >= 0.15:
        return "불안"
    if stress > -0.4:
        return "보통"
    return "안정"


# 시장 하락 직후 주의 — 근거: docs/band_study.md (v0.10 백테스트, 20종목, 1개월 예측의 1주 체크포인트).
# 예측 시점에 알 수 있는 구간 '직전 21거래일 SPY −5% 이하'에서 앞·뒤 절반 모두 1주 50% 적중률이 42% 미만 → 사전 기준의
# '수정 검토' 대상 (5거래일 격자 위치에 따라 판정은 경계선, 효과는 격자 5개 모두 35~43%로 안정). 넓히기는 2겹 확인에서
# 일관된 개선이 없었고 빗나감이 주로 위쪽으로 치우쳐 있어 모델은 그대로 두고, 그 상태일 때만 사이트에 주의를 표시합니다.
# 90% 범위는 기준에 걸리지 않았고 방향(반등)은 신호로 쓰지 않으므로 문구에 넣지 않습니다.
# 수치: 2026-12-31 재실행, 그 상태의 모든 거래일(189일, 하락기 20번)을 예측 시점으로 쓴 결과. '그 밖의 시기'는 5거래일 격자 420개 시점.
SELLOFF_RET21 = -0.05
SELLOFF_STUDY = {"period": "2017~2026", "episodes": 20, "days": 189, "cov50": 0.39, "base50": 0.50}
BAND_STUDY_URL = "https://github.com/mingue0425-sys/STk/blob/claude/scenario-stock-forecaster/docs/band_study.md"


def selloff_caution(market: MarketContext | None) -> str | None:
    """시장 하락 직후(직전 21거래일 SPY −5% 이하)면 단기 범위 주의 문구, 아니면 None.

    종목별 데이터 경고(data_warnings)·알림과는 별개인 시장 단위 표시입니다 (종목마다 반복하지 않음)."""
    r = market.spy_ret_21d if market is not None else None
    if r is None or not math.isfinite(r) or r > SELLOFF_RET21:
        return None
    s = SELLOFF_STUDY
    return (f"시장 하락 직후 — SPY 최근 21거래일 {r:+.1%}. {s['period']} 백테스트에서 SPY 가 21거래일 새 5% 넘게 내린 직후"
            f"(하락기 {s['episodes']}번, 해당 거래일 {s['days']}일)에는 1주 뒤 주가가 50% 범위 안에 든 비율이 {s['cov50']:.0%}로 "
            f"목표(50%)보다 낮았습니다 (그 밖의 시기 {s['base50']:.0%}, 1개월 예측 기준). "
            "지금은 1주 뒤 주가가 50% 범위를 벗어날 가능성이 평소보다 높을 수 있습니다.")


def market_context(
    spy: pd.DataFrame | None,
    vix: pd.DataFrame | None = None,
    vix3m: pd.DataFrame | None = None,
    as_of: pd.Timestamp | None = None,
) -> MarketContext | None:
    """주어진 시점(기본: 최신)까지의 데이터만으로 시장 환경을 계산합니다."""
    spy_px = None
    if spy is not None:
        col = "adj_close" if "adj_close" in spy else "close"
        spy_px = spy[col].astype(float).dropna()
        if as_of is not None:
            spy_px = spy_px.loc[:as_of]
    vix_s = _close(vix, as_of)
    vix3m_s = _close(vix3m, as_of)
    if (spy_px is None or len(spy_px) < 60) and vix_s is None:
        return None

    comps: dict[str, float] = {}
    vix_now = vix3m_now = rank = ratio = None
    if vix_s is not None:
        vix_now = float(vix_s.iloc[-1])
        hist = vix_s.iloc[-5 * TRADING_DAYS:]
        rank = float((hist <= vix_now).mean())
        comps["vix_rank"] = 2 * rank - 1
    if vix3m_s is not None and vix_now is not None:
        vix3m_now = float(vix3m_s.iloc[-1])
        if vix3m_now > 0:
            ratio = vix_now / vix3m_now
            comps["term"] = float(np.tanh((ratio - 0.92) / 0.06))

    spy_vol = trend = dd = ret21 = None
    if spy_px is not None and len(spy_px) >= 60:
        year = spy_px.iloc[-TRADING_DAYS:]
        dd = float(year.iloc[-1] / year.max() - 1)
        ret21 = float(spy_px.iloc[-1] / spy_px.iloc[-22] - 1)
        comps["drawdown"] = float(2 * np.tanh(-dd / 0.08) - 1)
        spy_vol = annualized_vol(log_returns(year))
        trend = analyze(spy_px, "SPY").trend_score

    num = sum(STRESS_WEIGHTS[k] * v for k, v in comps.items())
    den = sum(STRESS_WEIGHTS[k] for k in comps)
    stress = float(np.clip(num / den, -1, 1)) if den else 0.0
    as_of_date = (vix_s.index[-1] if vix_s is not None else spy_px.index[-1])
    return MarketContext(
        as_of=as_of_date,
        vix=vix_now,
        vix3m=vix3m_now,
        vix_rank=rank,
        term_ratio=ratio,
        spy_vol_1y=spy_vol,
        spy_trend_score=trend,
        spy_drawdown=dd,
        stress=stress,
        label=stress_label(stress),
        components=comps,
        spy_ret_21d=ret21,
    )


def forward_vol(
    stock_vol_1y: float,
    beta: float | None,
    market: MarketContext | None,
    horizon_days: int,
) -> float | None:
    """VIX 기반 종목 선행 변동성: β²·σ_시장(내재)² + σ_고유²."""
    if market is None or market.spy_vol_1y is None or not math.isfinite(stock_vol_1y):
        return None
    implied = market.implied_market_vol(horizon_days)
    if implied is None:
        return None
    b = 1.0 if beta is None or not math.isfinite(beta) else min(max(beta, 0.0), 3.5)
    idio_var = max(stock_vol_1y**2 - b**2 * market.spy_vol_1y**2, (0.3 * stock_vol_1y) ** 2)
    return math.sqrt(b**2 * implied**2 + idio_var)
