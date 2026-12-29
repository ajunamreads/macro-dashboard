"""
매크로 리스크 대시보드 일일 자동 수집 및 가공 파이프라인
- Agent 2 (데이터 엔지니어): FRED 및 Yahoo Finance에서 원천 시계열 수집
- Agent 3 (퀀트 분석): 변화폭(bp/%), VIX 기간구조, 국면(Regime) 판정 계산
- Agent 5 (QA 검증): 결측치/NaN 검증 후 data/dashboard_data.json 출력

설치 필요 패키지:
    pip install pandas numpy yfinance requests
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUTPUT_PATH = Path("data/dashboard_data.json")
LOOKBACK_DAYS = 3750  # 최대 10년(10Y) 차트 지원 (2020년 NBER 리세션 구간 포함)


# =============================================================================
# 1. [Agent 2] 데이터 수집 모듈 (FRED + Yahoo Finance)
# =============================================================================

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/json,text/plain,*/*",
}


def fetch_fred_series(series_id: str, lookback_days: int = LOOKBACK_DAYS) -> pd.Series:
    """
    FRED 시계열 수집기:
    1순위: FRED_API_KEY 환경변수가 있으면 공식 JSON API 호출 (GitHub Actions에서 가장 안정적)
    2순위: 키가 없으면 브라우저 헤더 + 재시도로 공개 CSV 엔드포인트 호출
    """
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    api_key = os.getenv("FRED_API_KEY", "").strip()

    # 1순위: 공식 FRED API (무료 키 보유 시)
    if api_key:
        api_url = (
            "https://api.stlouisfed.org/fred/series/observations"
            f"?series_id={series_id}&api_key={api_key}&file_type=json&observation_start={start_date}"
        )
        for attempt in range(3):
            try:
                resp = requests.get(api_url, headers=HTTP_HEADERS, timeout=25)
                resp.raise_for_status()
                obs = resp.json().get("observations", [])
                rows = [
                    (o["date"], o["value"])
                    for o in obs
                    if o.get("value") not in (None, "", ".")
                ]
                if not rows:
                    raise ValueError(f"FRED API 응답에 유효 데이터가 없습니다: {series_id}")
                df = pd.DataFrame(rows, columns=["date", "value"])
                df["date"] = pd.to_datetime(df["date"])
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                series = df.set_index("date")["value"].dropna()
                series.name = series_id
                return series
            except Exception as exc:
                print(f"[WARN] FRED API 실패 ({series_id}, 시도 {attempt + 1}/3): {exc}")
                time.sleep(1.5 * (attempt + 1))

    # 2순위: 공개 CSV 엔드포인트 (브라우저 헤더 + 3회 재시도)
    csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.get(csv_url, headers=HTTP_HEADERS, timeout=30)
            resp.raise_for_status()
            if "<html" in resp.text[:200].lower():
                raise ValueError("FRED가 CSV 대신 HTML(차단/오류 페이지)을 반환했습니다.")
            df = pd.read_csv(StringIO(resp.text))
            date_col, val_col = df.columns[0], df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col])
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            series = df.set_index(date_col)[val_col].dropna()
            series.name = series_id
            return series
        except Exception as exc:
            last_err = exc
            print(f"[WARN] FRED CSV 실패 ({series_id}, 시도 {attempt + 1}/3): {exc}")
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"FRED 수집 최종 실패 ({series_id}): {last_err}")


def fetch_yf_close(ticker: str, lookback_days: int = LOOKBACK_DAYS) -> pd.Series:
    """Yahoo Finance에서 일별 종가 시계열을 수집합니다."""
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
    """개별 소스 실패 시 전체 파이프라인 중단을 방지하는 래퍼."""
    try:
        return fetcher(*args, **kwargs)
    except Exception as exc:
        print(f"[WARN] 데이터 수집 실패 ({args}): {exc}")
        return pd.Series(dtype=float)


# =============================================================================
# 2. [Agent 3] 파생 지표 및 변화폭 계산 유틸리티
# =============================================================================

def clean_num(val: Any, digits: int = 2) -> Optional[float]:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), digits)


def fmt_val(val: Any, suffix: str = "", digits: int = 2, prefix: str = "", signed: bool = False) -> str:
    """None일 때 'None%' 대신 'N/A'를 반환하는 안전한 포맷터."""
    num = clean_num(val, digits)
    if num is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{prefix}{fmt.format(num)}{suffix}"


def latest_value(series: pd.Series) -> tuple[Optional[float], Optional[str]]:
    if series.empty:
        return None, None
    return float(series.iloc[-1]), series.index[-1].strftime("%Y-%m-%d")


def change_over_days(series: pd.Series, calendar_days: int, mode: str = "pct") -> Optional[float]:
    """지정된 일수 전 대비 변화량 계산 (mode: 'pct' | 'bp' | 'diff')."""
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
def build_aligned_timeseries(series_map: Dict[str, pd.Series], days: int = 3660) -> List[Dict[str, Any]]:
    """
    여러 시계열을 영업일 기준으로 병합·보정(ffill)하여 프론트엔드 차트용 배열로 변환.
    - 최근 1년(365일): 일간(Daily) 데이터 100% 유지
    - 1년 이전~최대 10년: 주간(Weekly) 마지막 영업일로 스마트 다운샘플링 (JSON 용량·렌더링 최적화)
    """
    여러 시계열을 영업일 기준으로 병합·보정(ffill)하여 프론트엔드 차트용 배열로 변환.
    - 최근 1년(365일): 일간(Daily) 데이터 100% 유지
    - 1년 이전~최대 6년: 주간(Weekly) 마지막 영업일로 스마트 다운샘플링 (JSON 용량·렌더링 최적화)
    """
    non_empty = {k: v for k, v in series_map.items() if not v.empty}
    if not non_empty:
        return []

    df = pd.DataFrame(non_empty).sort_index().ffill()
    last_dt = df.index[-1]
    cutoff = last_dt - timedelta(days=days)
    df = df[df.index >= cutoff]

    recent_cutoff = last_dt - timedelta(days=365)
    df_older = df[df.index < recent_cutoff]
    df_recent = df[df.index >= recent_cutoff]

    if not df_older.empty:
        # 주 단위 마지막 유효 영업일만 추출하여 장기(2Y~6Y) 차트 최적화
        df_older = df_older.groupby(df_older.index.to_period("W")).tail(1)
        df_combined = pd.concat([df_older, df_recent]).sort_index()
        df_combined = df_combined[~df_combined.index.duplicated(keep="last")]
    else:
        df_combined = df_recent

    records: List[Dict[str, Any]] = []
    for dt, row in df_combined.iterrows():
        entry: Dict[str, Any] = {"date": dt.strftime("%Y-%m-%d")}
        for col in df_combined.columns:
            entry[col] = clean_num(row[col], 3)
        records.append(entry)
    return records


def extract_recession_periods(usrec: pd.Series) -> List[Dict[str, str]]:
    """
    FRED 공식 NBER 리세션 지수(USREC: 1=침체, 0=확장)를
    차트 배경 하이라이트용 {start, end, label} 구간 배열로 변환합니다.
    향후 NBER가 사후적으로 새 리세션을 확정 발표하면 자동으로 반영됩니다.
    """
    fallback = [
        {"start": "2001-03-01", "end": "2001-11-30", "label": "닷컴 버블 리세션"},
        {"start": "2007-12-01", "end": "2009-06-30", "label": "글로벌 금융위기"},
        {"start": "2020-02-01", "end": "2020-04-30", "label": "코로나19 리세션"},
    ]
    if usrec.empty:
        return fallback

    s = usrec.sort_index()
    periods: List[Dict[str, str]] = []
    in_rec = False
    start_dt: Optional[pd.Timestamp] = None
    prev_dt: Optional[pd.Timestamp] = None

    for dt, val in s.items():
        is_rec = float(val) >= 0.5
        if is_rec and not in_rec:
            in_rec = True
            start_dt = dt
        elif not is_rec and in_rec and start_dt is not None and prev_dt is not None:
            end_dt = (prev_dt + pd.offsets.MonthEnd(0))
            periods.append({
                "start": start_dt.strftime("%Y-%m-%d"),
                "end": end_dt.strftime("%Y-%m-%d"),
                "label": "NBER 리세션",
            })
            in_rec = False
            start_dt = None
        prev_dt = dt

    if in_rec and start_dt is not None and prev_dt is not None:
        end_dt = (prev_dt + pd.offsets.MonthEnd(0))
        periods.append({
            "start": start_dt.strftime("%Y-%m-%d"),
            "end": end_dt.strftime("%Y-%m-%d"),
            "label": "NBER 리세션",
        })

    return periods if periods else fallback


def evaluate_card_statuses(m: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """8대 핵심 지표별 정량 기준표에 따라 안정/주의/경계/위험 단계와 자동 해석을 산출합니다."""
    results: Dict[str, Dict[str, Any]] = {}

    # 1. 미 10년물 & 회사채
    us10y = m.get("us10y")
    ccc = m.get("ccc_yield")
    if us10y is None and ccc is None:
        st, diag = "주의", "FRED 채권 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif (us10y is not None and us10y >= 5.0) or (ccc is not None and ccc >= 17.0):
        st = "위험"
        diag = f"미 10년물({us10y:.2f}%) 또는 CCC 회사채({ccc:.2f}%)가 임계치를 넘어 밸류에이션·신용 압박이 큽니다." if (us10y and ccc) else "고금리·신용 스트레스 위험 구간입니다."
    elif (us10y is not None and us10y >= 4.5) or (ccc is not None and ccc >= 14.0):
        st = "경계"
        diag = "고금리 부담과 저신용 채권 스프레드 확대를 경계해야 하는 구간입니다."
    elif (us10y is not None and us10y >= 4.2) or (ccc is not None and ccc >= 12.0):
        st = "주의"
        diag = "금리가 중립 상단에 머물며 할인율 부담을 점검할 시점입니다."
    else:
        st = "안정"
        diag = "국채 및 회사채 금리가 안정권에 머물고 있습니다."
    results["us10y"] = {
        "status": st,
        "meaning": "글로벌 자산의 할인율(중력). 금리가 높을수록 주식 밸류에이션과 기업 조달 비용을 압박합니다.",
        "criteria": "안정 3.5~4.2% · 주의 4.2~4.5% · 경계 4.5~5.0% · 위험 5.0%↑(CCC 17%↑)",
        "diagnosis": diag,
        "strategy": "고금리 구간에서는 현금흐름이 탄탄한 퀄리티 대형주·보험·에너지·단기채(MMF) 비중이 유리하며, 부채 비율이 높은 적자 성장주는 경계해야 합니다.",
    }

    # 2. 10Y-3M 커브
    curve = m.get("curve_10y3m")
    if curve is None:
        st, diag = "주의", "장단기 금리차 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif curve <= -0.5:
        st, diag = "위험", f"장단기 금리차({curve:+.2f}%p)가 깊은 역전 구간으로 경기 침체 선행 경고입니다."
    elif curve < 0.0:
        st, diag = "경계", f"장단기 금리차({curve:+.2f}%p)가 역전 상태입니다. 긴축 누적 영향을 점검하세요."
    elif curve < 0.5:
        st, diag = "주의", f"금리차({curve:+.2f}%p)가 정상화 초기 구간으로 경기 둔화 여부를 관찰해야 합니다."
    else:
        st, diag = "안정", f"장단기 금리차({curve:+.2f}%p)가 정상 우상향 구간에 안착해 있습니다."
    results["curve"] = {
        "status": st,
        "meaning": "경기 침체 선행 지표. 역전(-)은 긴축 과잉을, 역전 후 급격한 정상화(+)는 침체 직전 경계 신호를 뜻합니다.",
        "criteria": "안정 +0.5~+1.5%p · 주의 0~+0.5%p · 경계 -0.5~0%p · 위험 -0.5%p↓",
        "diagnosis": diag,
        "strategy": "커브 정상화 구간에서는 은행·산업재·인프라 등 경기 순환주를 선별 관찰하되, 장기금리 급등 동반 시 방어주(헬스케어·필수소비재)로 균형을 맞추세요.",
    }

    # 3. 연준 기준금리
    effr = m.get("effr")
    effr_60d_bp = m.get("effr_60d_bp") or 0
    if effr is None:
        st, diag = "주의", "연준 기준금리(FRED) 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif effr_60d_bp >= 15:
        st, diag = "위험", f"최근 실효금리가 상승({effr_60d_bp:+.0f}bp)하며 매파적 재긴축 기조가 확인됩니다."
    elif effr >= 4.0:
        st, diag = "경계", f"실효금리({effr:.2f}%)가 고금리 영역에 머물며 긴축 부담이 이어지고 있습니다."
    elif effr >= 3.0:
        st, diag = "주의", f"실효금리({effr:.2f}%)가 중립 상단에서 동결·조정 흐름을 보이고 있습니다."
    else:
        st, diag = "안정", "통화 정책이 완화적 또는 중립 금리 수준에서 안정되어 있습니다."
    results["fed_rate"] = {
        "status": st,
        "meaning": "통화 정책의 방향성(긴축 vs 완화). 절대 수준과 함께 인상·동결·인하 사이클 전환이 핵심입니다.",
        "criteria": "안정 완화/중립 · 주의 동결 유지 · 경계 고금리 장기화(4%↑) · 위험 재인상",
        "diagnosis": diag,
        "strategy": "고금리 장기화·재긴축 국면에서는 순현금 보유 빅테크, 고배당 가치주, 단기 국채 ETF가 방어력을 제공하며 레버리지 투자는 축소가 유효합니다.",
    }

    # 4. CBOE VIX
    vix = m.get("vix")
    vix_ratio = m.get("vix_ratio")
    if vix is None:
        st, diag = "주의", "VIX 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif vix >= 25.0 or (vix_ratio is not None and vix_ratio >= 1.0):
        st = "위험"
        diag = f"VIX({vix:.2f}) 급등 또는 백워데이션(VIX/3M {vix_ratio:.2f} ≥ 1.0)으로 패닉성 투매 주의 구간입니다." if vix_ratio else "단기 변동성 급등으로 패닉성 투매 주의 구간입니다."
    elif vix >= 20.0 or (vix_ratio is not None and vix_ratio >= 0.95):
        st = "경계"
        diag = f"VIX({vix:.2f})가 경계선(20)을 상회하나 기간구조(VIX/3M {vix_ratio:.2f})는 콘탱고를 유지 중입니다." if vix_ratio else "변동성 경계 구간입니다."
    elif vix >= 15.0:
        st, diag = "주의", f"VIX({vix:.2f})가 평년 중립 구간에서 완만한 경계심을 반영 중입니다."
    else:
        st, diag = "안정", f"VIX({vix:.2f})가 15 미만으로 시장 변동성과 공포 심리가 매우 안정적인 구간입니다."
    results["vix"] = {
        "status": st,
        "meaning": "향후 30일 주식시장 예상 변동성(공포지수). VIX/VIX3M이 1.0을 넘으면 단기 패닉 신호입니다.",
        "criteria": "안정 15 미만 · 주의 15~20 · 경계 20~25 · 위험 25↑ 또는 VIX/3M ≥ 1.0",
        "diagnosis": diag,
        "strategy": "VIX 20 이상 변동성 장세에서는 저변동성(Low-Vol)·필수소비재·유틸리티·방산 섹터로 변동성을 낮추고 우량주 분할 매수 전략이 유효합니다.",
    }

    # 5. 달러 인덱스 (DXY)
    dxy = m.get("dxy")
    dxy_1m = m.get("dxy_1m_pct") or 0
    if dxy is None:
        st, diag = "주의", "달러 인덱스 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif dxy >= 107.0 or dxy_1m >= 4.0:
        st, diag = "위험", f"강달러({dxy:.2f}, 1M {dxy_1m:+.1f}%)가 글로벌 유동성과 신흥국을 강하게 압박 중입니다."
    elif dxy >= 104.0:
        st, diag = "경계", f"DXY({dxy:.2f})가 104선을 상회하며 위험자산에 하방 압력으로 작용합니다."
    elif dxy >= 100.0:
        st, diag = "주의", f"DXY({dxy:.2f})가 100~104 박스권에서 방향성을 탐색 중입니다."
    else:
        st, diag = "안정", "완만한 약달러 환경으로 글로벌 유동성에 우호적입니다."
    results["dxy"] = {
        "status": st,
        "meaning": "글로벌 자금의 안전자산 쏠림과 신흥국 유동성 압박 강도를 보여줍니다.",
        "criteria": "안정 100 미만 · 주의 100~104 · 경계 104~107 · 위험 107↑(1M +4%↑)",
        "diagnosis": diag,
        "strategy": "강달러 국면에서는 미국 내수·소프트웨어·달러 매출 비중이 높은 국내 수출주(자동차·조선·방산)가 상대적으로 유리하고, 신흥국 내수주는 주의가 필요합니다.",
    }

    # 6. KOSPI
    kospi_1m = m.get("kospi_1m_pct")
    if kospi_1m is None:
        st, diag = "주의", "KOSPI 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif kospi_1m <= -7.0:
        st, diag = "위험", f"KOSPI가 최근 1개월 {kospi_1m:+.2f}% 급락하며 추세 이탈 신호가 발생했습니다."
    elif kospi_1m <= -3.0 or abs(kospi_1m) >= 6.0:
        st, diag = "경계", f"KOSPI 1개월 변동폭({kospi_1m:+.2f}%)이 확대되어 변동성 관리가 필요합니다."
    elif kospi_1m < 1.0:
        st, diag = "주의", f"KOSPI({kospi_1m:+.2f}%)가 횡보·숨고르기 흐름을 보이고 있습니다."
    else:
        st, diag = "안정", f"KOSPI가 완만한 추세 상승({kospi_1m:+.2f}%) 흐름을 유지 중입니다."
    results["kospi"] = {
        "status": st,
        "meaning": "글로벌 제조업·수출 경기 및 신흥국 위험자산 선호도를 반영하는 민감한 풍향계입니다.",
        "criteria": "안정 추세 상승 · 주의 횡보(±3%) · 경계 변동성 확대 · 위험 추세 이탈(-7%↓)",
        "diagnosis": diag,
        "strategy": "국내 증시 변동성 확대 시 실적 가시성이 뚜렷한 AI 반도체 밸류체인, 전력기기, 방산·조선 등 글로벌 수주 산업 중심의 압축 대응이 유효합니다.",
    }

    # 7. 금(GLD) / 원유(USO)
    gld_1m = m.get("gld_1m_pct")
    uso_1m = m.get("uso_1m_pct")
    if gld_1m is None and uso_1m is None:
        st, diag = "주의", "원자재 데이터 수집이 일시 지연되어 확인이 필요합니다."
    else:
        g_val = gld_1m or 0
        u_val = uso_1m or 0
        if g_val >= 5.0 and u_val <= -5.0:
            st, diag = "위험", f"금 급등({g_val:+.1f}%)과 원유 급락({u_val:+.1f}%)이 겹친 경기 침체·스태그 공포 신호입니다."
        elif (g_val <= -4.0 and u_val <= -4.0) or u_val >= 10.0:
            st, diag = "경계", f"금({g_val:+.1f}%)·원유({u_val:+.1f}%) 동반 약세 또는 유가 급등으로 유동성·물가 경계가 필요합니다."
        elif abs(g_val) >= 3.0 or abs(u_val) >= 4.0:
            st, diag = "주의", f"원자재 시장(GLD {g_val:+.1f}%, USO {u_val:+.1f}%)이 혼조·조정 흐름을 보이고 있습니다."
        else:
            st, diag = "안정", "금과 원유가 안정적인 범위에서 균형을 유지하고 있습니다."
    results["commodities"] = {
        "status": st,
        "meaning": "금은 통화가치 헤지·안전자산, 원유는 경기 수요·인플레 압력입니다. 동반 하락은 유동성 수축 신호입니다.",
        "criteria": "안정 균형 · 주의 혼조 · 경계 동반 약세(-4%↓)/유가 급등 · 위험 금↑+원유↓ 괴리",
        "diagnosis": diag,
        "strategy": "금·원유 동반 조정 시 현금성 자산과 금 분할 적립으로 유동성 수축에 대비하고, 유가 반등 시 에너지·정유·원자재 관련주 헤지를 고려하세요.",
    }

    # 8. 근원 CPI / 실업률
    cpi = m.get("core_cpi")
    unrate = m.get("unrate")
    if cpi is None and unrate is None:
        st, diag = "주의", "물가·고용(FRED) 데이터 수집이 일시 지연되어 확인이 필요합니다."
    elif (cpi is not None and cpi >= 3.3) or (unrate is not None and unrate >= 4.8):
        st, diag = "위험", "물가 재상승(3.3%↑) 또는 고용 급랭(4.8%↑)으로 연준 정책 딜레마가 심화되었습니다."
    elif (cpi is not None and cpi >= 2.8) or (unrate is not None and unrate >= 4.4):
        st = "경계"
        diag = f"근원 CPI({cpi:.1f}%)가 목표치(2%)를 크게 상회하며 연준 완화 여력을 제약하고 있습니다." if cpi is not None else "물가·고용 경계 구간입니다."
    elif (cpi is not None and cpi >= 2.5) or (unrate is not None and unrate >= 4.1):
        st, diag = "주의", "물가 둔화 속도 또는 실업률 상승 여부를 지속 관찰해야 합니다."
    else:
        st, diag = "안정", "물가(2%대 초중반)와 고용이 연준의 목표 범위에 근접해 있습니다."
    results["macro"] = {
        "status": st,
        "meaning": "연준의 양대 책무(물가 목표 2.0% + 완전고용). 물가 반등과 고용 둔화가 겹치면 스태그플레이션 위험이 커집니다.",
        "criteria": "안정 CPI ≤2.4% · 주의 2.5~2.7% · 경계 2.8~3.2% · 위험 3.3%↑ 또는 실업률 4.8%↑",
        "diagnosis": diag,
        "strategy": "끈적한 물가(2% 후반↑)와 견조한 고용 조합에서는 가격 전가력이 강한 플랫폼·필수소비재·헬스케어·에너지 섹터가 마진 방어에 유리합니다.",
    }

    return results


def evaluate_regime(metrics: Dict[str, Any], card_evals: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """8대 지표 판정 결과를 종합하여 리스크 점수(0~100), 4대 축 상태, 최종 결론을 산출합니다."""
    weight_map = {"안정": 15, "주의": 45, "경계": 72, "위험": 95}
    counts = {"안정": 0, "주의": 0, "경계": 0, "위험": 0}
    total_score = 0
    for ev in card_evals.values():
        st = ev["status"]
        counts[st] = counts.get(st, 0) + 1
        total_score += weight_map.get(st, 50)

    risk_score = round(total_score / max(1, len(card_evals)))
    rank = {"안정": 0, "주의": 1, "경계": 2, "위험": 3}

    def worst(keys: List[str]) -> str:
        return max(
            (card_evals[k]["status"] for k in keys if k in card_evals),
            key=lambda s: rank.get(s, 0),
            default="주의",
        )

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
        f"(종합 리스크 {risk_score}/100점). 상단 카드를 탭해 지표별 핵심 의미와 전략을 확인하세요."
    )

    if risk_score >= 75 or counts["위험"] >= 3:
        sector_outlook = (
            "과거 긴축 정점·신용 경색 구간(2022년 하반기 등)에서는 현금성 단기채(MMF), 헬스케어, 필수소비재, 방산·에너지 등 "
            "확실한 현금흐름과 방어력을 갖춘 섹터가 상대 강세를 보였습니다."
        )
    elif risk_score >= 55 or (counts["경계"] + counts["위험"]) >= 4:
        sector_outlook = (
            "과거 고금리·강달러가 동반된 혼합 경계 국면(2018년 하반기, 2023년 하반기)에서는 순현금 빅테크·AI 인프라·전력기기·방산·보험 등 "
            "실적 가시성과 가격 전가력이 높은 퀄리티 산업이 시장을 주도했습니다."
        )
    else:
        sector_outlook = (
            "과거 금리 안정·경기 연착륙 국면(1995년, 2019년)에서는 AI·반도체·소프트웨어 등 성장주와 함께 "
            "산업재·금융·중소형 우량주로 매기가 확산되는 흐름이 나타났습니다."
        )

    return {
        "title": title,
        "summary": summary,
        "sector_outlook": sector_outlook,
        "risk_score": risk_score,
        "counts": counts,
        "pillars": pillars,
    }


def discover_available_gemini_models(api_key: str) -> List[str]:
    """
    [미래 대비 자동 우회] 하드코딩된 모델들이 향후 종료(404)되거나 변경될 경우,
    Google AI Studio의 실시간 모델 목록 API를 조회해 현재 호출 가능한
    최신 텍스트 생성(generateContent) 모델들을 우선순위대로 자동 탐색합니다.
    """
    list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    excluded_keywords = (
        "tts", "image", "live", "audio", "embed", "aqa", "imagen",
        "veo", "lyria", "robotics", "transcribe", "deep-research",
        "vision", "1.5", "2.0", "2.5",
    )
    try:
        resp = requests.get(list_url, timeout=15)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        candidates: List[str] = []
        for m in models:
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            short_name = m.get("name", "").replace("models/", "").strip()
            lower_name = short_name.lower()
            if not short_name or not lower_name.startswith("gemini"):
                continue
            if any(bad in lower_name for bad in excluded_keywords):
                continue
            candidates.append(short_name)

        # 무료 티어 친화적 고속 모델(helium, flash, lite) 우선 정렬
        def priority_key(name: str) -> tuple[int, str]:
            ln = name.lower()
            if "helium" in ln:
                return (0, ln)
            if "flash" in ln and "lite" not in ln:
                return (1, ln)
            if "flash-lite" in ln or "lite" in ln:
                return (2, ln)
            return (3, ln)

        return sorted(list(dict.fromkeys(candidates)), key=priority_key)
    except Exception as exc:
        print(f"[WARN] Gemini 실시간 모델 자동 탐색 실패: {exc}")
        return []


def enhance_with_gemini(
    regime: Dict[str, Any], cards: List[Dict[str, Any]]
) -> tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    """
    [선택 기능] GEMINI_API_KEY 환경 변수가 설정된 경우,
    8대 지표의 최신 수치와 판정 상태를 Gemini API에 전달해
    맥락 기반의 종합 결론 및 지표별 최신 해석 문구를 생성합니다.
    - 1차: 최신 무료 티어 권장 모델 순차 시도 (gemini-helium → 3.8-flash → 3.6-flash → 3.5-flash-lite)
    - 2차: 향후 모델명 변경/종료 시 실시간 모델 목록 API로 자동 탐색 후 우회 호출
    - 3차: 모두 실패 시 기존 룰 기반 해석으로 안전 폴백
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[INFO] GEMINI_API_KEY 미설정 — 기본 룰 기반 해석을 사용합니다.")
        return regime, cards, False

    # 1차 후보: 2026년 12월 기준 최신 무료 티어 지원 모델 우선순위
    custom_model = os.getenv("GEMINI_MODEL", "").strip()
    primary_models = list(dict.fromkeys(
        m for m in [
            custom_model,
            "gemini-helium",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
        ]
        if m
    ))

    snapshot = [
        {
            "id": c["id"],
            "title": c["title"],
            "value": c["display_value"],
            "sub": c["sub_text"],
            "status": c.get("status", "주의"),
            "metrics": [
                {"label": sm["label"], "value": sm["value"], "change": sm.get("change_1m", "")}
                for sm in c.get("summary_metrics", [])
            ],
        }
        for c in cards
    ]

    prompt = (
        "당신은 20년 경력의 월스트리트 수석 매크로·주식 전략가입니다.\n"
        "아래 오늘의 8대 매크로 지표 최신 데이터를 종합 분석하여, 개인 및 기관 투자자가 실제 포트폴리오 전략에 바로 활용할 수 있도록 "
        "깊이 있고 구체적인 한국어 인사이트를 JSON으로 작성하세요.\n\n"
        "[출력 JSON 키 및 작성 가이드]\n"
        "1. regime_title (문자열, 35자 이내): 현재 시장 국면을 압축하는 임팩트 있는 한 줄 제목\n"
        "2. regime_summary (문자열, 180~260자, 2~3문장): 금리·커브·연준·변동성·달러·원자재·물가 간 상호작용을 꿰뚫는 거시 진단 및 핵심 리스크 포인트\n"
        "3. regime_sector_outlook (문자열, 180~260자, 2~3문장): 과거 유사했던 매크로 국면(예: 1995년 연착륙, 2018년 긴축 후반, 2022~2023년 고금리·강달러 등)을 구체적으로 언급하고, "
        "당시 상대 강세를 보였거나 현 국면에서 유망한 섹터·테마·산업(예: AI 인프라, 전력기기, 방산, 헬스케어, 보험, 순현금 빅테크 등)과 피해야 할 취약 업종을 제시\n"
        "4. diagnoses (객체, 각 카드 id를 키로 사용, 각 110~160자 2문장): 해당 지표의 최신 수치를 직접 인용해 현재 시장에 미치는 파급력과 숨은 의미를 전문가 시각으로 해석\n"
        "5. strategies (객체, 각 카드 id를 키로 사용, 각 100~150자 1~2문장): 해당 지표의 현 수준에서 유리한 구체적 섹터·산업·테마와 실전 포트폴리오 대응 전략(비중 조절, 스타일 선택 등)\n\n"
        f"[현재 종합 리스크 점수]: {regime.get('risk_score')}/100\n"
        f"[8대 지표 스냅샷]: {json.dumps(snapshot, ensure_ascii=False)}"
    )

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": 4096,
        },
    }

    def try_models(model_list: List[str]) -> tuple[bool, Optional[Exception]]:
        last_err: Optional[Exception] = None
        for model in model_list:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            try:
                resp = requests.post(endpoint, json=body, timeout=45)
                if resp.status_code in (404, 429):
                    print(f"[INFO] 모델 {model} 사용 불가({resp.status_code}) — 다음 후보 모델로 우회합니다.")
                    continue
                resp.raise_for_status()
                res_json = resp.json()
                raw_text = res_json["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_text)

                if isinstance(parsed.get("regime_title"), str) and parsed["regime_title"].strip():
                    regime["title"] = parsed["regime_title"].strip()
                if isinstance(parsed.get("regime_summary"), str) and parsed["regime_summary"].strip():
                    regime["summary"] = parsed["regime_summary"].strip()
                if isinstance(parsed.get("regime_sector_outlook"), str) and parsed["regime_sector_outlook"].strip():
                    regime["sector_outlook"] = parsed["regime_sector_outlook"].strip()

                diag_map = parsed.get("diagnoses", {})
                strat_map = parsed.get("strategies", {})
                for card in cards:
                    if isinstance(diag_map, dict):
                        ai_diag = diag_map.get(card["id"])
                        if isinstance(ai_diag, str) and ai_diag.strip():
                            card["diagnosis"] = ai_diag.strip()
                    if isinstance(strat_map, dict):
                        ai_strat = strat_map.get(card["id"])
                        if isinstance(ai_strat, str) and ai_strat.strip():
                            card["strategy"] = ai_strat.strip()

                print(f"[SUCCESS] Gemini({model}) 심층 AI 해석·섹터 전략 반영 완료")
                return True, None
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Gemini({model}) 호출 실패: {exc}")
        return False, last_err

    # 1차: 최신 권장 모델 순차 시도
    ok, last_err = try_models(primary_models)
    if ok:
        return regime, cards, True

    # 2차: 향후 모델명이 모두 바뀌었을 때 실시간 모델 목록 자동 탐색 후 최대 5개 우회 시도
    print("[INFO] 기본 후보 모델 모두 실패 — 실시간 사용 가능 모델 자동 탐색을 시도합니다.")
    discovered = [m for m in discover_available_gemini_models(api_key) if m not in primary_models][:5]
    if discovered:
        print(f"[INFO] 자동 탐색된 후보 모델: {discovered}")
        ok, last_err = try_models(discovered)
        if ok:
            return regime, cards, True

    print(f"[WARN] Gemini API 호출 최종 실패 — 기본 룰 기반 해석으로 폴백합니다: {last_err}")
    return regime, cards, False


# =============================================================================
# 3. 메인 파이프라인 실행 및 JSON 스키마 생성
# =============================================================================

def run_pipeline() -> Dict[str, Any]:
    print("[INFO] 외부 데이터 수집 시작...")

    # FRED 시계열
    dgs10 = safe_fetch(fetch_fred_series, "DGS10")
    t10y3m = safe_fetch(fetch_fred_series, "T10Y3M")
    t10y2y = safe_fetch(fetch_fred_series, "T10Y2Y")
    fed_upper = safe_fetch(fetch_fred_series, "DFEDTARU")
    fed_lower = safe_fetch(fetch_fred_series, "DFEDTARL")
    effr = safe_fetch(fetch_fred_series, "EFFR")
    bb_yield = safe_fetch(fetch_fred_series, "BAMLH0A1HYBBEY")
    ccc_yield = safe_fetch(fetch_fred_series, "BAMLH0A3HYCEY")
    core_cpi_idx = safe_fetch(fetch_fred_series, "CPILFESL", lookback_days=4100)
    unrate = safe_fetch(fetch_fred_series, "UNRATE", lookback_days=4100)
    usrec = safe_fetch(fetch_fred_series, "USREC", lookback_days=4100)

    # Yahoo Finance 시계열
    vix = safe_fetch(fetch_yf_close, "^VIX")
    vix3m = safe_fetch(fetch_yf_close, "^VIX3M")
    dxy = safe_fetch(fetch_yf_close, "DX-Y.NYB")
    kospi = safe_fetch(fetch_yf_close, "^KS11")
    sp500 = safe_fetch(fetch_yf_close, "^GSPC")
    gld = safe_fetch(fetch_yf_close, "GLD")
    uso = safe_fetch(fetch_yf_close, "USO")

    # [폴백] FRED 미 10년물·10Y-3M 수집 실패 시 Yahoo Finance(^TNX, ^IRX)로 자동 대체
    if dgs10.empty:
        print("[INFO] FRED DGS10 비어있음 → Yahoo Finance ^TNX로 대체 수집")
        dgs10 = safe_fetch(fetch_yf_close, "^TNX")
    if t10y3m.empty and not dgs10.empty:
        irx = safe_fetch(fetch_yf_close, "^IRX")
        if not irx.empty:
            print("[INFO] FRED T10Y3M 비어있음 → Yahoo Finance (^TNX - ^IRX)로 대체 계산")
            df_c = pd.DataFrame({"y10": dgs10, "m3": irx}).sort_index().ffill().dropna()
            t10y3m = (df_c["y10"] - df_c["m3"]).rename("T10Y3M")

    # Core CPI YoY (%) 계산
    core_cpi_yoy = (core_cpi_idx.pct_change(12) * 100).dropna() if len(core_cpi_idx) > 12 else pd.Series(dtype=float)

    # VIX / VIX3M 기간구조 비율
    vix_ratio_series = (vix / vix3m).dropna() if (not vix.empty and not vix3m.empty) else pd.Series(dtype=float)

    # 최신값 추출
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
    v_uso, _ = latest_value(uso)
    v_cpi, d_cpi = latest_value(core_cpi_yoy)
    v_unrate, _ = latest_value(unrate)
    v_bb, _ = latest_value(bb_yield)
    v_ccc, _ = latest_value(ccc_yield)

    # 변화폭 계산
    us10y_60d_bp = change_over_days(dgs10, 60, "bp")
    us10y_1m_bp = change_over_days(dgs10, 30, "bp")
    curve_1m_bp = change_over_days(t10y3m, 30, "bp")
    effr_60d_bp = change_over_days(effr, 60, "bp")
    bb_1m_bp = change_over_days(bb_yield, 30, "bp")
    ccc_1m_bp = change_over_days(ccc_yield, 30, "bp")
    vix_1m_pct = change_over_days(vix, 30, "pct")
    dxy_1m_pct = change_over_days(dxy, 30, "pct")
    kospi_1m_pct = change_over_days(kospi, 30, "pct")
    gld_1m_pct = change_over_days(gld, 30, "pct")
    uso_1m_pct = change_over_days(uso, 30, "pct")

    eval_inputs = {
        "us10y": v_us10y,
        "ccc_yield": v_ccc,
        "curve_10y3m": v_curve,
        "effr": v_effr,
        "effr_60d_bp": effr_60d_bp,
        "vix": v_vix,
        "vix_ratio": v_vix_ratio,
        "dxy": v_dxy,
        "dxy_1m_pct": dxy_1m_pct,
        "kospi_1m_pct": kospi_1m_pct,
        "gld_1m_pct": gld_1m_pct,
        "uso_1m_pct": uso_1m_pct,
        "core_cpi": v_cpi,
        "unrate": v_unrate,
    }
    card_evals = evaluate_card_statuses(eval_inputs)

    # 상단 8개 지표 카드 구성
    cards = [
        {
            "id": "us10y",
            "title": "미 10년물",
            "sidebar_desc": "금리와 신용 부담이 커졌나?",
            "display_value": fmt_val(v_us10y, "%"),
            "sub_text": f"60일 대비 {us10y_60d_bp:+.0f}bp" if us10y_60d_bp is not None else "-",
            "updated_at": d_us10y,
            "chart_title": "미국 국채·회사채 비교",
            "chart_subtitle": "미국 국채 10년물과 미국 회사채의 등급별 실효수익률을 비교합니다. (1bp = 0.01%p)",
            "unit": "%",
            "change_unit": "bp",
            "summary_metrics": [
                {"label": "미국 국채 10년물", "value": fmt_val(v_us10y, "%"), "change_1m": f"1개월 대비 {us10y_1m_bp:+.1f}bp" if us10y_1m_bp is not None else "-", "color": "#059669"},
                {"label": "CCC 이하 회사채", "value": fmt_val(v_ccc, "%"), "change_1m": f"1개월 대비 {ccc_1m_bp:+.1f}bp" if ccc_1m_bp is not None else "-", "color": "#991b1b"},
                {"label": "BB 회사채", "value": fmt_val(v_bb, "%"), "change_1m": f"1개월 대비 {bb_1m_bp:+.1f}bp" if bb_1m_bp is not None else "-", "color": "#1d4ed8"},
            ],
            "series_meta": [
                {"key": "us10y", "name": "미국 국채 10년물", "color": "#059669"},
                {"key": "ccc", "name": "CCC 이하 회사채", "color": "#991b1b"},
                {"key": "bb", "name": "BB 회사채", "color": "#1d4ed8"},
            ],
            "timeseries": build_aligned_timeseries({"us10y": dgs10, "ccc": ccc_yield, "bb": bb_yield}, days=3660),
        },
        {
            "id": "curve",
            "title": "10Y-3M 커브",
            "sidebar_desc": "경기 둔화 신호가 있나?",
            "display_value": fmt_val(v_curve, "%p", signed=True),
            "sub_text": ("정상화" if v_curve >= 0 else "역전 경고") if v_curve is not None else "수집 지연",
            "updated_at": d_curve,
            "chart_title": "장단기 금리차 (경기 둔화 신호)",
            "chart_subtitle": "10Y-3M 및 10Y-2Y 스프레드 추이와 0% 기준선을 점검합니다. (1bp = 0.01%p)",
            "unit": "%p",
            "change_unit": "bp",
            "summary_metrics": [
                {"label": "10Y-3M 스프레드", "value": fmt_val(v_curve, "%p", signed=True), "change_1m": f"1개월 대비 {curve_1m_bp:+.0f}bp" if curve_1m_bp is not None else "-", "color": "#2563eb"},
            ],
            "series_meta": [
                {"key": "t10y3m", "name": "10Y-3M 금리차", "color": "#2563eb"},
                {"key": "t10y2y", "name": "10Y-2Y 금리차", "color": "#7c3aed"},
            ],
            "timeseries": build_aligned_timeseries({"t10y3m": t10y3m, "t10y2y": t10y2y}, days=3660),
        },
        {
            "id": "fed_rate",
            "title": "연준 기준금리",
            "sidebar_desc": "통화 정책 긴축 강도는?",
            "display_value": f"{clean_num(v_fed_l, 2):.2f}~{clean_num(v_fed_u, 2):.2f}%" if (v_fed_u is not None and v_fed_l is not None) else "N/A",
            "sub_text": f"실효 {fmt_val(v_effr, '%')} · {d_effr[5:] if d_effr else '-'}",
            "updated_at": d_effr,
            "chart_title": "연준 기준금리 및 실효금리(EFFR)",
            "chart_subtitle": "연준 목표 금리 상·하단과 실제 시장 실효금리 추이를 비교합니다.",
            "unit": "%",
            "change_unit": "bp",
            "summary_metrics": [
                {"label": "실효 연방기금금리", "value": fmt_val(v_effr, "%"), "change_1m": f"60일 대비 {effr_60d_bp:+.0f}bp" if effr_60d_bp is not None else "-", "color": "#0284c7"},
            ],
            "series_meta": [
                {"key": "upper", "name": "기준금리 상단", "color": "#94a3b8"},
                {"key": "effr", "name": "실효금리(EFFR)", "color": "#0284c7"},
                {"key": "lower", "name": "기준금리 하단", "color": "#cbd5e1"},
            ],
            "timeseries": build_aligned_timeseries({"upper": fed_upper, "effr": effr, "lower": fed_lower}, days=3660),
        },
        {
            "id": "vix",
            "title": "CBOE VIX",
            "sidebar_desc": "주가가 얼마나 흔들릴까?",
            "display_value": fmt_val(v_vix),
            "sub_text": f"VIX/3M {fmt_val(v_vix_ratio)}" if v_vix_ratio is not None else "-",
            "updated_at": d_vix,
            "chart_title": "시장 변동성 (VIX & 기간구조)",
            "chart_subtitle": "단기 공포지수(VIX)와 중기 변동성(VIX3M)을 함께 추적합니다.",
            "unit": "pt",
            "change_unit": "%",
            "summary_metrics": [
                {"label": "CBOE VIX", "value": fmt_val(v_vix), "change_1m": f"1개월 대비 {vix_1m_pct:+.1f}%" if vix_1m_pct is not None else "-", "color": "#dc2626"},
                {"label": "VIX / VIX3M 비율", "value": fmt_val(v_vix_ratio), "change_1m": "1.0↑ 단기 패닉 주의", "color": "#d97706"},
            ],
            "series_meta": [
                {"key": "vix", "name": "VIX (1개월)", "color": "#dc2626"},
                {"key": "vix3m", "name": "VIX3M (3개월)", "color": "#475569"},
            ],
            "timeseries": build_aligned_timeseries({"vix": vix, "vix3m": vix3m}, days=3660),
        },
        {
            "id": "dxy",
            "title": "달러 (DXY)",
            "sidebar_desc": "강달러 압력이 커졌나?",
            "display_value": fmt_val(v_dxy),
            "sub_text": f"1개월 대비 {dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-",
            "updated_at": d_dxy,
            "chart_title": "미국 달러 인덱스 (DXY)",
            "chart_subtitle": "글로벌 유동성과 신흥국 자금 흐름에 영향을 주는 달러 강도를 확인합니다.",
            "unit": "pt",
            "change_unit": "%",
            "summary_metrics": [
                {"label": "달러 인덱스", "value": fmt_val(v_dxy), "change_1m": f"1개월 대비 {dxy_1m_pct:+.1f}%" if dxy_1m_pct is not None else "-", "color": "#0f766e"},
            ],
            "series_meta": [
                {"key": "dxy", "name": "DXY 인덱스", "color": "#0f766e"},
            ],
            "timeseries": build_aligned_timeseries({"dxy": dxy}, days=3660),
        },
        {
            "id": "kospi",
            "title": "KOSPI",
            "sidebar_desc": "국내 증시 상대 강도는?",
            "display_value": f"{v_kospi:,.1f}" if v_kospi is not None else "N/A",
            "sub_text": f"1개월 대비 {kospi_1m_pct:+.2f}%" if kospi_1m_pct is not None else "-",
            "updated_at": d_kospi,
            "chart_title": "KOSPI vs S&P 500 상대 추이",
            "chart_subtitle": "국내 증시(KOSPI)와 미국 대표 지수(S&P 500)의 흐름을 비교합니다.",
            "unit": "pt",
            "change_unit": "%",
            "summary_metrics": [
                {"label": "KOSPI", "value": f"{v_kospi:,.1f}" if v_kospi is not None else "N/A", "change_1m": f"1개월 대비 {kospi_1m_pct:+.2f}%" if kospi_1m_pct is not None else "-", "color": "#2563eb"},
            ],
            "series_meta": [
                {"key": "kospi", "name": "KOSPI", "color": "#2563eb"},
                {"key": "sp500", "name": "S&P 500", "color": "#64748b"},
            ],
            "timeseries": build_aligned_timeseries({"kospi": kospi, "sp500": sp500}, days=3660),
        },
        {
            "id": "commodities",
            "title": "금(GLD) / 원유",
            "sidebar_desc": "안전자산 vs 인플레 자산",
            "display_value": fmt_val(v_gld, digits=1, prefix="$"),
            "sub_text": f"1M 금 {gld_1m_pct:+.1f}% · 원유 {uso_1m_pct:+.1f}%" if (gld_1m_pct is not None and uso_1m_pct is not None) else "-",
            "updated_at": d_gld,
            "chart_title": "원자재 비교 (금 GLD vs 원유 USO)",
            "chart_subtitle": "안전자산(금)과 인플레이션·경기 민감 자산(원유)의 상대 강도를 비교합니다.",
            "unit": "$",
            "change_unit": "%",
            "summary_metrics": [
                {"label": "금 (GLD)", "value": fmt_val(v_gld, digits=1, prefix="$"), "change_1m": f"1개월 대비 {gld_1m_pct:+.1f}%" if gld_1m_pct is not None else "-", "color": "#ca8a04"},
                {"label": "원유 (USO)", "value": fmt_val(v_uso, digits=1, prefix="$"), "change_1m": f"1개월 대비 {uso_1m_pct:+.1f}%" if uso_1m_pct is not None else "-", "color": "#334155"},
            ],
            "series_meta": [
                {"key": "gld", "name": "금 (GLD)", "color": "#ca8a04"},
                {"key": "uso", "name": "원유 (USO)", "color": "#334155"},
            ],
            "timeseries": build_aligned_timeseries({"gld": gld, "uso": uso}, days=3660),
        },
        {
            "id": "macro",
            "title": "근원 CPI / 실업률",
            "sidebar_desc": "물가와 고용은 안정적인가?",
            "display_value": f"{clean_num(v_cpi, 1)}% / {clean_num(v_unrate, 1)}%" if (v_cpi is not None and v_unrate is not None) else "N/A",
            "sub_text": f"기준월 {d_cpi[:7] if d_cpi else '-'}",
            "updated_at": d_cpi,
            "chart_title": "미국 물가(Core CPI YoY) 및 실업률",
            "chart_subtitle": "연준의 양대 책무인 물가 안정과 고용 시장 추이를 월간 데이터로 확인합니다.",
            "unit": "%",
            "change_unit": "bp",
            "summary_metrics": [
                {"label": "근원 CPI (YoY)", "value": fmt_val(v_cpi, "%", digits=1), "change_1m": "전년 동월 대비 · 월간" if v_cpi is not None else "-", "color": "#e11d48"},
                {"label": "실업률", "value": fmt_val(v_unrate, "%", digits=1), "change_1m": "미국 전체 · 월간" if v_unrate is not None else "-", "color": "#0284c7"},
            ],
            "series_meta": [
                {"key": "core_cpi", "name": "근원 CPI (YoY %)", "color": "#e11d48"},
                {"key": "unrate", "name": "실업률 (%)", "color": "#0284c7"},
            ],
            "timeseries": build_aligned_timeseries({"core_cpi": core_cpi_yoy, "unrate": unrate}, days=3660),
        },
    ]
    # 각 카드에 정량 판정(status), 핵심 의미(meaning), 판정 기준(criteria), 해석(diagnosis), 전략(strategy) 주입
    for card in cards:
        ev = card_evals.get(card["id"], {})
        card["status"] = ev.get("status", "주의")
        card["meaning"] = ev.get("meaning", "")
        card["criteria"] = ev.get("criteria", "")
        card["diagnosis"] = ev.get("diagnosis", "")
        card["strategy"] = ev.get("strategy", "")

    regime = evaluate_regime(eval_inputs, card_evals)
    regime, cards, ai_used = enhance_with_gemini(regime, cards)
    recessions = extract_recession_periods(usrec)

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ai_enhanced": ai_used,
        "recessions": recessions,
        "regime": regime,
        "cards": cards,
    }
    return payload


def validate_and_save(payload: Dict[str, Any], path: Path = OUTPUT_PATH) -> None:
    """[Agent 5] 출력 JSON 무결성 검증 및 저장."""
    assert len(payload["cards"]) == 8, "상단 카드는 반드시 8개여야 합니다."
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    print(f"[SUCCESS] {path} 저장 완료 ({len(serialized):,} bytes)")


if __name__ == "__main__":
    data = run_pipeline()
    validate_and_save(data)
