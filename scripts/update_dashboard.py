"""
매크로 리스크 대시보드 일일 자동 수집 및 가공 파이프라인
설치 필요 패키지: pip install pandas numpy yfinance requests
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUTPUT_PATH = Path("data/dashboard_data.json")
LOOKBACK_DAYS = 420


def fetch_fred_series(series_id: str, lookback_days: int = LOOKBACK_DAYS) -> pd.Series:
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    series = df.set_index(date_col)[val_col].dropna()
    series.name = series_id
    return series


def fetch_yf_close(ticker: str, lookback_days: int = LOOKBACK_DAYS) -> pd.Series:
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"Yahoo Finance에서 {ticker} 데이터를 가져오지 못했습니다.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = pd.to_numeric(close, errors="coerce").dropna()
    close.name = ticker
    return close


def safe_fetch(fetcher, *args, **kwargs) -> pd.Series:
    try:
        return fetcher(*args, **kwargs)
    except Exception as exc:
        print(f"[WARN] 데이터 수집 실패 ({args}): {exc}")
        return pd.Series(dtype=float)


def clean_num(val: Any, digits: int = 2) -> Optional[float]:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), digits)


def latest_value(series: pd.Series) -> tuple[Optional[float], Optional[str]]:
    if series.empty:
        return None, None
    return float(series.iloc[-1]), series.index[-1].strftime("%Y-%m-%d")


def change_over_days(series: pd.Series, calendar_days: int, mode: str = "pct") -> Optional[float]:
    if series.empty or len(series) < 2:
        return None
    end_date = series.index[-1]
    target_date = end_date - timedelta(days=calendar_days)
    past = series[series.index <= target_date]
    base_val = float(series.iloc[0]) if past.empty else float(past.iloc[-1])
    curr_val = float(series.iloc[-1])
    if mode == "bp":
        return round((curr_val - base_val) * 100, 1)
    if mode == "diff":
        return round(curr_val - base_val, 2)
    if base_val == 0:
        return None
    return round(((curr_val - base_val) / base_val) * 100, 2)


def build_aligned_timeseries(series_map: Dict[str, pd.Series], days: int = 180) -> List[Dict[str, Any]]:
    non_empty = {k: v for k, v in series_map.items() if not v.empty}
    if not non_empty:
        return []
    df = pd.DataFrame(non_empty).sort_index().ffill()
    cutoff = df.index[-1] - timedelta(days=days)
    df = df[df.index >= cutoff]
    records: List[Dict[str, Any]] = []
    for dt, row in df.iterrows():
        entry: Dict[str, Any] = {"date": dt.strftime("%Y-%m-%d")}
        for col in df.columns:
            entry[col] = clean_num(row[col], 3)
        records.append(entry)
    return records


def evaluate_regime(metrics: Dict[str, Any]) -> Dict[str, Any]:
    kospi_1m = metrics.get("kospi_1m_pct") or 0
    trend_status = "정상" if kospi_1m > 1 else ("경계" if kospi_1m < -2 else "중립")
    curve = metrics.get("curve_10y3m") or 0
    breadth_status = "반전" if curve > 0 else "경계"
    vix = metrics.get("vix") or 15
    vix_ratio = metrics.get("vix_ratio") or 0.9
    vol_status = "경계" if (vix >= 25 or vix_ratio >= 1.0) else ("중립" if vix >= 18 else "정상")
    us10y = metrics.get("us10y") or 4.0
    ccc = metrics.get("ccc_yield") or 12.0
    macro_status = "경계" if (us10y >= 4.5 or ccc >= 14.0) else "중립"

    pillars = [
        {"id": "trend", "label": "추세", "status": trend_status},
        {"id": "breadth", "label": "참여 폭", "status": breadth_status},
        {"id": "volatility", "label": "변동성·심리", "status": vol_status},
        {"id": "macro_credit", "label": "거시·신용", "status": macro_status},
    ]
    warn_cnt = sum(1 for p in pillars if p["status"] == "경계")
    if warn_cnt >= 3:
        title, score = "고위험 방어 구간 — 현금 비중 확대 및 리스크 축소", 80
    elif warn_cnt >= 1:
        title, score = "혼합 경계 구간 — 선별 대응 및 변동성 관리", 55
    else:
        title, score = "안정 확장 구간 — 추세 추종 및 분할 매수 유효", 25

    return {
        "title": title,
        "summary": f"핵심 4개 축 중 경계 {warn_cnt}개 감지. 금리·신용 스프레드 및 변동성 추이를 점검하세요.",
        "risk_score": score,
        "pillars": pillars,
    }


def run_pipeline() -> Dict[str, Any]:
    dgs10 = safe_fetch(fetch_fred_series, "DGS10")
    t10y3m = safe_fetch(fetch_fred_series, "T10Y3M")
    t10y2y = safe_fetch(fetch_fred_series, "T10Y2Y")
    fed_upper = safe_fetch(fetch_fred_series, "DFEDTARU")
    fed_lower = safe_fetch(fetch_fred_series, "DFEDTARL")
    effr = safe_fetch(fetch_fred_series, "EFFR")
    bb_yield = safe_fetch(fetch_fred_series, "BAMLH0A1HYBBEY")
    ccc_yield = safe_fetch(fetch_fred_series, "BAMLH0A3HYCEY")
    core_cpi_idx = safe_fetch(fetch_fred_series, "CPILFESL", lookback_days=600)
    unrate = safe_fetch(fetch_fred_series, "UNRATE", lookback_days=600)

    vix = safe_fetch(fetch_yf_close, "^VIX")
    vix3m = safe_fetch(fetch_yf_close, "^VIX3M")
    dxy = safe_fetch(fetch_yf_close, "DX-Y.NYB")
    kospi = safe_fetch(fetch_yf_close, "^KS11")
    sp500 = safe_fetch(fetch_yf_close, "^GSPC")
    gld = safe_fetch(fetch_yf_close, "GLD")
    uso = safe_fetch(fetch_yf_close, "USO")

    core_cpi_yoy = (core_cpi_idx.pct_change(12) * 100).dropna() if len(core_cpi_idx) > 12 else pd.Series(dtype=float)
    vix_ratio_series = (vix / vix3m).dropna() if (not vix.empty and not vix3m.empty) else pd.Series(dtype=float)

    v_us10y, d_us10y = latest_value(dgs10)
    v_curve, d_curve = latest_value(t10y3m)
    v_fed_u, _ = latest_value(fed_upper)
    v_fed_l, _ = latest_value(fed_lower)
    v_effr, d_effr = latest_value(effr)
    v_vix, d_vix = latest_value(vix)
    v_vix_ratio, _ = latest_value(vix_ratio_series)
    v_dxy, d_dxy = latest_value(dxy)
    v_kospi, d_kospi = latest_value(kospi)
    v_gld, d_gld = latest_value(gld)
    v_cpi, d_cpi = latest_value(core_cpi_yoy)
    v_unrate, _ = latest_value(unrate)
    v_bb, _ = latest_value(bb_yield)
    v_ccc, _ = latest_value(ccc_yield)

    us10y_60d_bp = change_over_days(dgs10, 60, "bp")
    us10y_1m_bp = change_over_days(dgs10, 30, "bp")
    bb_1m_bp = change_over_days(bb_yield, 30, "bp")
    ccc_1m_bp = change_over_days(ccc_yield, 30, "bp")
    dxy_1m_pct = change_over_days(dxy, 30, "pct")
    kospi_1m_pct = change_over_days(kospi, 30, "pct")
    gld_1m_pct = change_over_days(gld, 30, "pct")
    uso_1m_pct = change_over_days(uso, 30, "pct")

    cards = [
        {
            "id": "us10y", "title": "미 10년물",
            "display_value": f"{clean_num(v_us10y, 2)}%" if v_us10y is not None else "N/A",
            "sub_text": f"60D {us10y_60d_bp:+.0f}bp" if us10y_60d_bp is not None else "-",
            "updated_at": d_us10y,
            "chart_title": "미국 국채·회사채 비교",
            "chart_subtitle": "미국 국채 10년물과 미국 회사채의 등급별 실효수익률을 비교합니다.",
            "unit": "%", "change_unit": "bp",
            "summary_metrics": [
                {"label": "미국 국채 10년물", "value": f"{clean_num(v_us10y, 2)}%", "change_1m": f"{us10y_1m_bp:+.1f}bp" if us10y_1m_bp is not None else "-", "color": "#059669"},
                {"label": "CCC 이하 회사채", "value": f"{clean_num(v_ccc, 2)}%", "change_1m": f"{ccc_1m_bp:+.1f}bp" if ccc_1m_bp is not None else "-", "color": "#991b1b"},
                {"label": "BB 회사채", "value": f"{clean_num(v_bb, 2)}%", "change_1m": f"{bb_1m_bp:+.1f}bp" if bb_1m_bp is not None else "-", "color": "#1d4ed8"},
            ],
            "series_meta": [
                {"key": "us10y", "name": "미국 국채 10년물", "color": "#059669"},
                {"key": "ccc", "name": "CCC 이하 회사채", "color": "#991b1b"},
                {"key": "bb", "name": "BB 회사채", "color": "#1d4ed8"},
            ],
            "timeseries": build_aligned_timeseries({"us10y": dgs10, "ccc": ccc_yield, "bb": bb_yield}, days=180),
        },
        {
            "id": "curve", "title": "10Y-3M 커브",
            "display_value": f"{v_curve:+.2f}%p" if v_curve is not None else "N/A",
            "sub_text": "정상화" if (v_curve or 0) >= 0 else "역전 경고",
            "updated_at": d_curve,
            "chart_title": "장단기 금리차 (경기 둔화 신호)",
            "chart_subtitle": "10Y-3M 및 10Y-2Y 스프레드 추이와 0% 기준선을 점검합니다.",
            "unit": "%p", "change_unit": "bp",
            "summary_metrics": [
                {"label": "10Y-3M 스프레드", "value": f"{v_curve:+.2f}%p" if v_curve is not None else "N/A", "change_1m": f"{change_over_days(t10y3m, 30, 'bp'):+.0f}bp" if not t10y3m.empty else "-", "color": "#2563eb"},
            ],
            "series_meta": [
                {"key": "t10y3m", "name": "10Y-3M 금리차", "color": "#2563eb"},
                {"key": "t10y2y", "name": "10Y-2Y 금리차", "color": "#7c3aed"},
            ],
            "timeseries": build_aligned_timeseries({"t10y3m": t10y3m, "t10y2y": t10y2y}, days=365),
        },
        {
            "id": "fed_rate", "title": "연준 기준금리",
            "display_value": f"{clean_num(v_fed_l, 2)}~{clean_num(v_fed_u, 2)}%" if v_fed_u is not None else "N/A",
            "sub_text": f"실효 {clean_num(v_effr, 2)}% · {d_effr[5:] if d_effr else '-'}",
            "updated_at": d_effr,
            "chart_title": "연준 기준금리 및 실효금리(EFFR)",
            "chart_subtitle": "연준 목표 금리 상·하단과 실제 시장 실효금리 추이를 비교합니다.",
            "unit": "%", "change_unit": "bp",
            "summary_metrics": [
                {"label": "실효 연방기금금리", "value": f"{clean_num(v_effr, 2)}%", "change_1m": "유지", "color": "#0284c7"},
            ],
            "series_meta": [
                {"key": "upper", "name": "기준금리 상단", "color": "#94a3b8"},
                {"key": "effr", "name": "실효금리(EFFR)", "color": "#0284c7"},
                {"key": "lower", "name": "기준금리 하단", "color": "#cbd5e1"},
            ],
            "timeseries": build_aligned_timeseries({"upper": fed_upper, "effr": effr, "lower": fed_lower}, days=365),
        },
        {
            "id": "vix", "title": "CBOE VIX",
            "display_value": f"{clean_num(v_vix, 2)}" if v_vix is not None else "N/A",
            "sub_text": f"VIX/3M {clean_num(v_vix_ratio, 2)}" if v_vix_ratio is not None else "-",
            "updated_at": d_vix,
            "chart_title": "시장 변동성 (VIX & 기간구조)",
            "chart_subtitle": "단기 공포지수(VIX)와 중기 변동성(VIX3M)을 함께 추적합니다.",
            "unit": "pt", "change_unit": "%",
            "summary_metrics": [
                {"label": "CBOE VIX", "value": f"{clean_num(v_vix, 2)}", "change_1m": f"{change_over_days(vix, 30, 'pct'):+.1f}%" if not vix.empty else "-", "color": "#dc2626"},
                {"label": "VIX / VIX3M 비율", "value": f"{clean_num(v_vix_ratio, 2)}", "change_1m": "1.0↑ 백워데이션 주의", "color": "#d97706"},
            ],
            "series_meta": [
                {"key": "vix", "name": "VIX (1개월)", "color": "#dc2626"},
                {"key": "vix3m", "name": "VIX3M (3개월)", "color": "#475569"},
            ],
            "timeseries": build_aligned_timeseries({"vix": vix, "vix3m": vix3m}, days=180),
        },
        {
            "id": "dxy", "title": "달러 (DXY)",
            "display_value": f"{clean_num(v_dxy, 2)}" if v_dxy is not None else "N/A",
            "sub_text": f"1M {dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-",
            "updated_at": d_dxy,
            "chart_title": "미국 달러 인덱스 (DXY)",
            "chart_subtitle": "글로벌 유동성과 신흥국 자금 흐름에 영향을 주는 달러 강도를 확인합니다.",
            "unit": "pt", "change_unit": "%",
            "summary_metrics": [
                {"label": "달러 인덱스", "value": f"{clean_num(v_dxy, 2)}", "change_1m": f"{dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-", "color": "#0f766e"},
            ],
            "series_meta": [{"key": "dxy", "name": "DXY 인덱스", "color": "#0f766e"}],
            "timeseries": build_aligned_timeseries({"dxy": dxy}, days=180),
        },
        {
            "id": "kospi", "title": "KOSPI",
            "display_value": f"{v_kospi:,.1f}" if v_kospi is not None else "N/A",
            "sub_text": f"1M {kospi_1m_pct:+.2f}%" if kospi_1m_pct is not None else "-",
            "updated_at": d_kospi,
            "chart_title": "KOSPI vs S&P 500 상대 추이",
            "chart_subtitle": "국내 증시(KOSPI)와 미국 대표 지수(S&P 500)의 흐름을 비교합니다.",
            "unit": "pt", "change_unit": "%",
            "summary_metrics": [
                {"label": "KOSPI", "value": f"{v_kospi:,.1f}" if v_kospi is not None else "N/A", "change_1m": f"{kospi_1m_pct:+.2f}%" if kospi_1m_pct is not None else "-", "color": "#2563eb"},
            ],
            "series_meta": [
                {"key": "kospi", "name": "KOSPI", "color": "#2563eb"},
                {"key": "sp500", "name": "S&P 500", "color": "#64748b"},
            ],
            "timeseries": build_aligned_timeseries({"kospi": kospi, "sp500": sp500}, days=180),
        },
        {
            "id": "commodities", "title": "금(GLD) / 원유",
            "display_value": f"${clean_num(v_gld, 1)}" if v_gld is not None else "N/A",
            "sub_text": f"GLD {gld_1m_pct:+.1f}% · USO {uso_1m_pct:+.1f}%" if (gld_1m_pct is not None and uso_1m_pct is not None) else "-",
            "updated_at": d_gld,
            "chart_title": "원자재 비교 (금 GLD vs 원유 USO)",
            "chart_subtitle": "안전자산(금)과 인플레이션·경기 민감 자산(원유)의 상대 강도를 비교합니다.",
            "unit": "$", "change_unit": "%",
            "summary_metrics": [
                {"label": "금 (GLD)", "value": f"${clean_num(v_gld, 1)}", "change_1m": f"{gld_1m_pct:+.1f}%" if gld_1m_pct is not None else "-", "color": "#ca8a04"},
                {"label": "원유 (USO)", "value": f"${clean_num(latest_value(uso)[0], 1)}", "change_1m": f"{uso_1m_pct:+.1f}%" if uso_1m_pct is not None else "-", "color": "#334155"},
            ],
            "series_meta": [
                {"key": "gld", "name": "금 (GLD)", "color": "#ca8a04"},
                {"key": "uso", "name": "원유 (USO)", "color": "#334155"},
            ],
            "timeseries": build_aligned_timeseries({"gld": gld, "uso": uso}, days=180),
        },
        {
            "id": "macro", "title": "근원 CPI / 실업률",
            "display_value": f"{clean_num(v_cpi, 1)}% / {clean_num(v_unrate, 1)}%" if (v_cpi is not None and v_unrate is not None) else "N/A",
            "sub_text": f"기준월 {d_cpi[:7] if d_cpi else '-'}",
            "updated_at": d_cpi,
            "chart_title": "미국 물가(Core CPI YoY) 및 실업률",
            "chart_subtitle": "연준의 양대 책무인 물가 안정과 고용 시장 추이를 월간 데이터로 확인합니다.",
            "unit": "%", "change_unit": "bp",
            "summary_metrics": [
                {"label": "근원 CPI (YoY)", "value": f"{clean_num(v_cpi, 1)}%", "change_1m": "월간 발표", "color": "#e11d48"},
                {"label": "실업률", "value": f"{clean_num(v_unrate, 1)}%", "change_1m": "월간 발표", "color": "#0284c7"},
            ],
            "series_meta": [
                {"key": "core_cpi", "name": "근원 CPI (YoY %)", "color": "#e11d48"},
                {"key": "unrate", "name": "실업률 (%)", "color": "#0284c7"},
            ],
            "timeseries": build_aligned_timeseries({"core_cpi": core_cpi_yoy, "unrate": unrate}, days=365),
        },
    ]

    regime = evaluate_regime({
        "kospi_1m_pct": kospi_1m_pct, "curve_10y3m": v_curve, "vix": v_vix,
        "vix_ratio": v_vix_ratio, "us10y": v_us10y, "ccc_yield": v_ccc,
    })

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "regime": regime,
        "cards": cards,
    }


def validate_and_save(payload: Dict[str, Any], path: Path = OUTPUT_PATH) -> None:
    assert len(payload["cards"]) == 8, "상단 카드는 반드시 8개여야 합니다."
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    print(f"[SUCCESS] {path} 저장 완료 ({len(serialized):,} bytes)")


if __name__ == "__main__":
    data = run_pipeline()
    validate_and_save(data)
