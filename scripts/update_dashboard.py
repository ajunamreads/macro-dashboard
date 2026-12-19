"""
매크로 리스크 대시보드 일일 자동 수집 및 가공 파이프라인
설치 필요 패키지: pip install pandas numpy yfinance requests
"""
from __future__ import annotations

import json
import math
import os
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


def evaluate_card_statuses(m: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}

    us10y, ccc = m.get("us10y"), m.get("ccc_yield")
    if (us10y is not None and us10y >= 5.0) or (ccc is not None and ccc >= 17.0):
        st = "위험"
        diag = f"미 10년물({us10y:.2f}%) 또는 CCC 회사채({ccc:.2f}%)가 임계치를 넘어 밸류에이션·신용 압박이 큽니다." if (us10y and ccc) else "고금리·신용 스트레스 위험 구간입니다."
    elif (us10y is not None and us10y >= 4.5) or (ccc is not None and ccc >= 14.0):
        st, diag = "경계", "고금리 부담과 저신용 채권 스프레드 확대를 경계해야 하는 구간입니다."
    elif (us10y is not None and us10y >= 4.2) or (ccc is not None and ccc >= 12.0):
        st, diag = "주의", "금리가 중립 상단에 머물며 할인율 부담을 점검할 시점입니다."
    else:
        st, diag = "안정", "국채 및 회사채 금리가 안정권에 머물고 있습니다."
    results["us10y"] = {
        "status": st,
        "meaning": "글로벌 자산의 할인율(중력). 금리가 높을수록 주식 밸류에이션과 기업 조달 비용을 압박합니다.",
        "criteria": "안정 3.5~4.2% · 주의 4.2~4.5% · 경계 4.5~5.0% · 위험 5.0%↑(CCC 17%↑)",
        "diagnosis": diag,
    }

    curve = m.get("curve_10y3m")
    if curve is not None and curve <= -0.5:
        st, diag = "위험", f"장단기 금리차({curve:+.2f}%p)가 깊은 역전 구간으로 경기 침체 선행 경고입니다."
    elif curve is not None and curve < 0.0:
        st, diag = "경계", f"장단기 금리차({curve:+.2f}%p)가 역전 상태입니다. 긴축 누적 영향을 점검하세요."
    elif curve is not None and curve < 0.5:
        st, diag = "주의", f"금리차({curve:+.2f}%p)가 정상화 초기 구간으로 경기 둔화 여부를 관찰해야 합니다."
    else:
        st, diag = "안정", f"장단기 금리차({curve:+.2f}%p)가 정상 우상향 구간에 안착해 있습니다." if curve is not None else "정상 구간입니다."
    results["curve"] = {
        "status": st,
        "meaning": "경기 침체 선행 지표. 역전(-)은 긴축 과잉을, 역전 후 급격한 정상화(+)는 침체 직전 경계 신호를 뜻합니다.",
        "criteria": "안정 +0.5~+1.5%p · 주의 0~+0.5%p · 경계 -0.5~0%p · 위험 -0.5%p↓",
        "diagnosis": diag,
    }

    effr, effr_60d_bp = m.get("effr"), m.get("effr_60d_bp") or 0
    if effr_60d_bp >= 15:
        st, diag = "위험", f"최근 실효금리가 상승({effr_60d_bp:+.0f}bp)하며 매파적 재긴축 기조가 확인됩니다."
    elif effr is not None and effr >= 4.0:
        st, diag = "경계", f"실효금리({effr:.2f}%)가 고금리 영역에 머물며 긴축 부담이 이어지고 있습니다."
    elif effr is not None and effr >= 3.0:
        st, diag = "주의", f"실효금리({effr:.2f}%)가 중립 상단에서 동결·조정 흐름을 보이고 있습니다."
    else:
        st, diag = "안정", "통화 정책이 완화적 또는 중립 금리 수준에서 안정되어 있습니다."
    results["fed_rate"] = {
        "status": st,
        "meaning": "통화 정책의 방향성(긴축 vs 완화). 절대 수준과 함께 인상·동결·인하 사이클 전환이 핵심입니다.",
        "criteria": "안정 완화/중립 · 주의 동결 유지 · 경계 고금리 장기화(4%↑) · 위험 재인상",
        "diagnosis": diag,
    }

    vix, vix_ratio = m.get("vix"), m.get("vix_ratio")
    if (vix is not None and vix >= 25.0) or (vix_ratio is not None and vix_ratio >= 1.0):
        st = "위험"
        diag = f"VIX({vix:.2f}) 급등 또는 백워데이션(VIX/3M {vix_ratio:.2f} ≥ 1.0)으로 패닉성 투매 주의 구간입니다." if (vix and vix_ratio) else "단기 변동성 급등으로 패닉성 투매 주의 구간입니다."
    elif (vix is not None and vix >= 20.0) or (vix_ratio is not None and vix_ratio >= 0.95):
        st = "경계"
        diag = f"VIX({vix:.2f})가 경계선(20)을 상회하나 기간구조(VIX/3M {vix_ratio:.2f})는 콘탱고를 유지 중입니다." if (vix and vix_ratio) else "변동성 경계 구간입니다."
    elif vix is not None and vix >= 15.0:
        st, diag = "주의", f"VIX({vix:.2f})가 평년 중립 구간에서 완만한 경계심을 반영 중입니다."
    else:
        st, diag = "안정", f"VIX({vix:.2f})가 15 미만으로 시장 변동성과 공포 심리가 매우 안정적인 구간입니다." if vix else "시장 변동성과 공포 심리가 매우 안정적인 구간입니다."
    results["vix"] = {
        "status": st,
        "meaning": "향후 30일 주식시장 예상 변동성(공포지수). VIX/VIX3M이 1.0을 넘으면 단기 패닉 신호입니다.",
        "criteria": "안정 15 미만 · 주의 15~20 · 경계 20~25 · 위험 25↑ 또는 VIX/3M ≥ 1.0",
        "diagnosis": diag,
    }

    dxy, dxy_1m = m.get("dxy"), m.get("dxy_1m_pct") or 0
    if (dxy is not None and dxy >= 107.0) or dxy_1m >= 4.0:
        st, diag = "위험", f"강달러({dxy:.2f}, 1M {dxy_1m:+.1f}%)가 글로벌 유동성과 신흥국을 강하게 압박 중입니다." if dxy else "강달러 위험 구간입니다."
    elif dxy is not None and dxy >= 104.0:
        st, diag = "경계", f"DXY({dxy:.2f})가 104선을 상회하며 위험자산에 하방 압력으로 작용합니다."
    elif dxy is not None and dxy >= 100.0:
        st, diag = "주의", f"DXY({dxy:.2f})가 100~104 박스권에서 방향성을 탐색 중입니다."
    else:
        st, diag = "안정", "완만한 약달러 환경으로 글로벌 유동성에 우호적입니다."
    results["dxy"] = {
        "status": st,
        "meaning": "글로벌 자금의 안전자산 쏠림과 신흥국 유동성 압박 강도를 보여줍니다.",
        "criteria": "안정 100 미만 · 주의 100~104 · 경계 104~107 · 위험 107↑(1M +4%↑)",
        "diagnosis": diag,
    }

    kospi_1m = m.get("kospi_1m_pct")
    if kospi_1m is not None and kospi_1m <= -7.0:
        st, diag = "위험", f"KOSPI가 최근 1개월 {kospi_1m:+.2f}% 급락하며 추세 이탈 신호가 발생했습니다."
    elif kospi_1m is not None and (kospi_1m <= -3.0 or abs(kospi_1m) >= 6.0):
        st, diag = "경계", f"KOSPI 1개월 변동폭({kospi_1m:+.2f}%)이 확대되어 변동성 관리가 필요합니다."
    elif kospi_1m is not None and kospi_1m < 1.0:
        st, diag = "주의", f"KOSPI({kospi_1m:+.2f}%)가 횡보·숨고르기 흐름을 보이고 있습니다."
    else:
        st, diag = "안정", f"KOSPI가 완만한 추세 상승({kospi_1m:+.2f}%) 흐름을 유지 중입니다." if kospi_1m is not None else "안정 흐름입니다."
    results["kospi"] = {
        "status": st,
        "meaning": "글로벌 제조업·수출 경기 및 신흥국 위험자산 선호도를 반영하는 민감한 풍향계입니다.",
        "criteria": "안정 추세 상승 · 주의 횡보(±3%) · 경계 변동성 확대 · 위험 추세 이탈(-7%↓)",
        "diagnosis": diag,
    }

    gld_1m, uso_1m = m.get("gld_1m_pct") or 0, m.get("uso_1m_pct") or 0
    if gld_1m >= 5.0 and uso_1m <= -5.0:
        st, diag = "위험", f"금 급등({gld_1m:+.1f}%)과 원유 급락({uso_1m:+.1f}%)이 겹친 경기 침체·스태그 공포 신호입니다."
    elif (gld_1m <= -4.0 and uso_1m <= -4.0) or uso_1m >= 10.0:
        st, diag = "경계", f"금({gld_1m:+.1f}%)·원유({uso_1m:+.1f}%) 동반 약세 또는 유가 급등으로 유동성·물가 경계가 필요합니다."
    elif abs(gld_1m) >= 3.0 or abs(uso_1m) >= 4.0:
        st, diag = "주의", f"원자재 시장(GLD {gld_1m:+.1f}%, USO {uso_1m:+.1f}%)이 혼조·조정 흐름을 보이고 있습니다."
    else:
        st, diag = "안정", "금과 원유가 안정적인 범위에서 균형을 유지하고 있습니다."
    results["commodities"] = {
        "status": st,
        "meaning": "금은 통화가치 헤지·안전자산, 원유는 경기 수요·인플레 압력입니다. 동반 하락은 유동성 수축 신호입니다.",
        "criteria": "안정 균형 · 주의 혼조 · 경계 동반 약세(-4%↓)/유가 급등 · 위험 금↑+원유↓ 괴리",
        "diagnosis": diag,
    }

    cpi, unrate = m.get("core_cpi"), m.get("unrate")
    if (cpi is not None and cpi >= 3.3) or (unrate is not None and unrate >= 4.8):
        st, diag = "위험", "물가 재상승(3.3%↑) 또는 고용 급랭(4.8%↑)으로 연준 정책 딜레마가 심화되었습니다."
    elif (cpi is not None and cpi >= 2.8) or (unrate is not None and unrate >= 4.4):
        st, diag = "경계", f"근원 CPI({cpi:.1f}%)가 목표치(2%)를 크게 상회하며 연준 완화 여력을 제약하고 있습니다." if cpi else "물가·고용 경계 구간입니다."
    elif (cpi is not None and cpi >= 2.5) or (unrate is not None and unrate >= 4.1):
        st, diag = "주의", "물가 둔화 속도 또는 실업률 상승 여부를 지속 관찰해야 합니다."
    else:
        st, diag = "안정", "물가(2%대 초중반)와 고용이 연준의 목표 범위에 근접해 있습니다."
    results["macro"] = {
        "status": st,
        "meaning": "연준의 양대 책무(물가 목표 2.0% + 완전고용). 물가 반등과 고용 둔화가 겹치면 스태그플레이션 위험이 커집니다.",
        "criteria": "안정 CPI ≤2.4% · 주의 2.5~2.7% · 경계 2.8~3.2% · 위험 3.3%↑ 또는 실업률 4.8%↑",
        "diagnosis": diag,
    }
    return results


def evaluate_regime(metrics: Dict[str, Any], card_evals: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    weight_map = {"안정": 15, "주의": 45, "경계": 72, "위험": 95}
    counts = {"안정": 0, "주의": 0, "경계": 0, "위험": 0}
    total_score = 0
    for ev in card_evals.values():
        st = ev["status"]
        counts[st] = counts.get(st, 0) + 1
        total_score += weight_map.get(st, 50)
    risk_score = round(total_score / max(1, len(card_evals)))
    rank = {"안정": 0, "주의": 1, "경계": 2, "위험": 3}
    worst = lambda keys: max((card_evals[k]["status"] for k in keys if k in card_evals), key=lambda s: rank.get(s, 0), default="주의")
    pillars = [
        {"id": "rates", "label": "금리·정책", "status": worst(["us10y", "fed_rate"])},
        {"id": "cycle", "label": "경기·커브", "status": worst(["curve", "macro"])},
        {"id": "volatility", "label": "변동성·증시", "status": worst(["vix", "kospi"])},
        {"id": "liquidity", "label": "달러·원자재", "status": worst(["dxy", "commodities"])},
    ]
    if risk_score >= 75 or counts["위험"] >= 3:
        title = "위험 방어 구간 — 리스크 자산 축소 및 현금 비중 확대"
    elif risk_score >= 55 or (counts["경계"] + counts["위험"]) >= 4:
        title = "혼합 경계 구간 — 선별 대응 및 변동성 관리"
    elif risk_score >= 35:
        title = "주의 관찰 구간 — 핵심 지표 방향성 확인 후 대응"
    else:
        title = "안정 확장 구간 — 우량 자산 중심 추세 추종 유효"
    summary = (
        f"8대 지표 판정: 위험 {counts['위험']} · 경계 {counts['경계']} · 주의 {counts['주의']} · 안정 {counts['안정']} "
        f"(종합 리스크 {risk_score}/100점). 상단 카드를 탭해 지표별 핵심 의미와 기준을 확인하세요."
    )
    return {"title": title, "summary": summary, "risk_score": risk_score, "counts": counts, "pillars": pillars}


def enhance_with_gemini(regime: Dict[str, Any], cards: List[Dict[str, Any]]) -> tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[INFO] GEMINI_API_KEY 미설정 — 기본 룰 기반 해석을 사용합니다.")
        return regime, cards, False
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    snapshot = [
        {
            "id": c["id"], "title": c["title"], "value": c["display_value"],
            "sub": c["sub_text"], "status": c.get("status", "주의"),
            "metrics": [{"label": sm["label"], "value": sm["value"], "change": sm.get("change_1m", "")} for sm in c.get("summary_metrics", [])],
        }
        for c in cards
    ]
    prompt = (
        "당신은 월스트리트 매크로 전략가입니다. 아래 오늘의 8대 매크로 지표 최신 데이터를 분석해 "
        "한국어로 간결하고 통찰력 있는 해석을 JSON으로 작성하세요.\n"
        "- regime_title: 현재 시장 국면 한 줄 요약 (32자 이내)\n"
        "- regime_summary: 8개 지표의 상호작용을 반영한 종합 결론 및 대응 팁 (110자 이내 1~2문장)\n"
        "- diagnoses: 각 카드 id를 키로 하는 1문장 현재 해석 (각 65자 이내, 실제 수치 언급)\n\n"
        f"[현재 종합 리스크 점수]: {regime.get('risk_score')}/100\n"
        f"[8대 지표 스냅샷]: {json.dumps(snapshot, ensure_ascii=False)}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
    }
    try:
        resp = requests.post(endpoint, json=body, timeout=30)
        resp.raise_for_status()
        parsed = json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
        if isinstance(parsed.get("regime_title"), str) and parsed["regime_title"].strip():
            regime["title"] = parsed["regime_title"].strip()
        if isinstance(parsed.get("regime_summary"), str) and parsed["regime_summary"].strip():
            regime["summary"] = parsed["regime_summary"].strip()
        diag_map = parsed.get("diagnoses", {})
        if isinstance(diag_map, dict):
            for card in cards:
                ai_diag = diag_map.get(card["id"])
                if isinstance(ai_diag, str) and ai_diag.strip():
                    card["diagnosis"] = ai_diag.strip()
        print(f"[SUCCESS] Gemini({model}) AI 해석 반영 완료")
        return regime, cards, True
    except Exception as exc:
        print(f"[WARN] Gemini API 호출 실패 — 기본 룰 기반 해석으로 폴백합니다: {exc}")
        return regime, cards, False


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
    effr_60d_bp = change_over_days(effr, 60, "bp")
    bb_1m_bp = change_over_days(bb_yield, 30, "bp")
    ccc_1m_bp = change_over_days(ccc_yield, 30, "bp")
    dxy_1m_pct = change_over_days(dxy, 30, "pct")
    kospi_1m_pct = change_over_days(kospi, 30, "pct")
    gld_1m_pct = change_over_days(gld, 30, "pct")
    uso_1m_pct = change_over_days(uso, 30, "pct")

    eval_inputs = {
        "us10y": v_us10y, "ccc_yield": v_ccc, "curve_10y3m": v_curve,
        "effr": v_effr, "effr_60d_bp": effr_60d_bp, "vix": v_vix,
        "vix_ratio": v_vix_ratio, "dxy": v_dxy, "dxy_1m_pct": dxy_1m_pct,
        "kospi_1m_pct": kospi_1m_pct, "gld_1m_pct": gld_1m_pct,
        "uso_1m_pct": uso_1m_pct, "core_cpi": v_cpi, "unrate": v_unrate,
    }
    card_evals = evaluate_card_statuses(eval_inputs)

    cards = [
        {
            "id": "us10y", "title": "미 10년물", "sidebar_desc": "금리와 신용 부담이 커졌나?",
            "display_value": f"{clean_num(v_us10y, 2)}%" if v_us10y is not None else "N/A",
            "sub_text": f"60D {us10y_60d_bp:+.0f}bp" if us10y_60d_bp is not None else "-",
            "updated_at": d_us10y, "chart_title": "미국 국채·회사채 비교",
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
            "id": "curve", "title": "10Y-3M 커브", "sidebar_desc": "경기 둔화 신호가 있나?",
            "display_value": f"{v_curve:+.2f}%p" if v_curve is not None else "N/A",
            "sub_text": "정상화" if (v_curve or 0) >= 0 else "역전 경고",
            "updated_at": d_curve, "chart_title": "장단기 금리차 (경기 둔화 신호)",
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
            "id": "fed_rate", "title": "연준 기준금리", "sidebar_desc": "통화 정책 긴축 강도는?",
            "display_value": f"{clean_num(v_fed_l, 2)}~{clean_num(v_fed_u, 2)}%" if v_fed_u is not None else "N/A",
            "sub_text": f"실효 {clean_num(v_effr, 2)}% · {d_effr[5:] if d_effr else '-'}",
            "updated_at": d_effr, "chart_title": "연준 기준금리 및 실효금리(EFFR)",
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
            "id": "vix", "title": "CBOE VIX", "sidebar_desc": "주가가 얼마나 흔들릴까?",
            "display_value": f"{clean_num(v_vix, 2)}" if v_vix is not None else "N/A",
            "sub_text": f"VIX/3M {clean_num(v_vix_ratio, 2)}" if v_vix_ratio is not None else "-",
            "updated_at": d_vix, "chart_title": "시장 변동성 (VIX & 기간구조)",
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
            "id": "dxy", "title": "달러 (DXY)", "sidebar_desc": "강달러 압력이 커졌나?",
            "display_value": f"{clean_num(v_dxy, 2)}" if v_dxy is not None else "N/A",
            "sub_text": f"1M {dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-",
            "updated_at": d_dxy, "chart_title": "미국 달러 인덱스 (DXY)",
            "chart_subtitle": "글로벌 유동성과 신흥국 자금 흐름에 영향을 주는 달러 강도를 확인합니다.",
            "unit": "pt", "change_unit": "%",
            "summary_metrics": [
                {"label": "달러 인덱스", "value": f"{clean_num(v_dxy, 2)}", "change_1m": f"{dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-", "color": "#0f766e"},
            ],
            "series_meta": [{"key": "dxy", "name": "DXY 인덱스", "color": "#0f766e"}],
            "timeseries": build_aligned_timeseries({"dxy": dxy}, days=180),
        },
        {
            "id": "kospi", "title": "KOSPI", "sidebar_desc": "국내 증시 상대 강도는?",
            "display_value": f"{v_kospi:,.1f}" if v_kospi is not None else "N/A",
            "sub_text": f"1M {kospi_1m_pct:+.2f}%" if kospi_1m_pct is not None else "-",
            "updated_at": d_kospi, "chart_title": "KOSPI vs S&P 500 상대 추이",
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
            "id": "commodities", "title": "금(GLD) / 원유", "sidebar_desc": "안전자산 vs 인플레 자산",
            "display_value": f"${clean_num(v_gld, 1)}" if v_gld is not None else "N/A",
            "sub_text": f"GLD {gld_1m_pct:+.1f}% · USO {uso_1m_pct:+.1f}%" if (gld_1m_pct is not None and uso_1m_pct is not None) else "-",
            "updated_at": d_gld, "chart_title": "원자재 비교 (금 GLD vs 원유 USO)",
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
            "id": "macro", "title": "근원 CPI / 실업률", "sidebar_desc": "물가와 고용은 안정적인가?",
            "display_value": f"{clean_num(v_cpi, 1)}% / {clean_num(v_unrate, 1)}%" if (v_cpi is not None and v_unrate is not None) else "N/A",
            "sub_text": f"기준월 {d_cpi[:7] if d_cpi else '-'}",
            "updated_at": d_cpi, "chart_title": "미국 물가(Core CPI YoY) 및 실업률",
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

    for card in cards:
        ev = card_evals.get(card["id"], {})
        card["status"] = ev.get("status", "주의")
        card["meaning"] = ev.get("meaning", "")
        card["criteria"] = ev.get("criteria", "")
        card["diagnosis"] = ev.get("diagnosis", "")

    regime = evaluate_regime(eval_inputs, card_evals)
    regime, cards, ai_used = enhance_with_gemini(regime, cards)

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ai_enhanced": ai_used,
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
