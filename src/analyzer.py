import os
import json
import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from yfinance import EquityQuery

warnings.filterwarnings("ignore")

KOSPI_COUNT = 200
KOSDAQ_COUNT = 200
LOOKBACK_DAYS = 260
MIN_HISTORY = 90
TOP_N = 30

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "docs", "data")
STOCK_NAMES_PATH = os.path.join(BASE_DIR, "src", "stock_names.json")
os.makedirs(DATA_DIR, exist_ok=True)


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def pct_rank(s):
    return s.rank(pct=True, na_option="bottom") * 100.0


def get_ret(s, n):
    if len(s) <= n or s.iloc[-1 - n] == 0:
        return np.nan
    return (s.iloc[-1] / s.iloc[-1 - n] - 1.0) * 100.0


def rsi(s, p=14):
    d = s.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    ag = gain.ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
    al = loss.ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
    rs = ag / al.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def atr(df, p=14):
    pc = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - pc).abs(),
            (df["low"] - pc).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / p, adjust=False, min_periods=p).mean()


def load_names_cache() -> dict:
    if not os.path.exists(STOCK_NAMES_PATH):
        return {}
    try:
        with open(STOCK_NAMES_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        return {
            str(k).strip().zfill(6): str(v).strip()
            for k, v in raw.items()
            if str(k).strip() and str(v).strip() and str(v).strip().lower() != "nan"
        }
    except Exception as e:
        print(f"[한글명] 캐시 로드 실패: {e}")
        return {}


def save_names_cache(cache: dict) -> None:
    if not cache:
        return
    os.makedirs(os.path.dirname(STOCK_NAMES_PATH), exist_ok=True)
    with open(STOCK_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def fetch_korean_names(yf_tickers: list, cache: dict) -> dict:
    codes = []
    for t in yf_tickers:
        code_6 = str(t).strip().split(".")[0].zfill(6)
        if code_6 and code_6 not in codes:
            codes.append(code_6)

    missing = [c for c in codes if c not in cache]
    if not missing:
        return cache

    updated = False

    # 1) FinanceDataReader KRX 상장 종목 목록
    try:
        import FinanceDataReader as fdr

        lst = fdr.StockListing("KRX")
        code_col = "Code" if "Code" in lst.columns else "Symbol"
        if code_col in lst.columns and "Name" in lst.columns:
            name_lookup = {
                str(c).strip().zfill(6): str(n).strip()
                for c, n in zip(lst[code_col], lst["Name"])
                if str(c).strip() and str(n).strip() and str(n).strip().lower() != "nan"
            }
            for c in list(missing):
                if name_lookup.get(c):
                    cache[c] = name_lookup[c]
                    updated = True
    except Exception as e:
        print(f"[한글명] FinanceDataReader 실패: {e}")

    # 2) 네이버 모바일 API (남은 종목만)
    remaining = [c for c in missing if c not in cache]
    for c in remaining:
        try:
            r = requests.get(
                f"https://m.stock.naver.com/api/stock/{c}/basic",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            nm = r.json().get("stockName") if r.status_code == 200 else None
            if nm and str(nm).strip():
                cache[c] = str(nm).strip()
                updated = True
        except Exception as e:
            print(f"[한글명] 네이버 조회 실패 {c}: {e}")
        time.sleep(0.25)

    if updated:
        save_names_cache(cache)

    left = [c for c in missing if c not in cache]
    print(
        f"[한글명] 신규 {len(missing)}개 중 {len(missing) - len(left)}개 성공"
        + (f", 실패(영문명/티커 유지): {left}" if left else "")
    )
    return cache


def resolve_kr_name(yf_ticker: str, fallback_name: str, name_map: dict) -> str:
    code_6 = str(yf_ticker).strip().split(".")[0].zfill(6)
    return name_map.get(code_6) or fallback_name or yf_ticker


def get_top(exchange, market, n):
    q = EquityQuery(
        "and",
        [
            EquityQuery("eq", ["region", "kr"]),
            EquityQuery("eq", ["exchange", exchange]),
        ],
    )
    try:
        res = yf.screen(
            q,
            offset=0,
            size=n,
            sortField="intradaymarketcap",
            sortAsc=False,
        )
    except Exception as e:
        print(f"[{market} 스크리닝 오류] {e}")
        return pd.DataFrame()

    rows = []
    for x in res.get("quotes", []):
        sym = x.get("symbol")
        if not sym or not (sym.endswith(".KS") or sym.endswith(".KQ")):
            continue
        rows.append(
            {
                "ticker": sym,
                "raw_name": x.get("shortName") or x.get("longName") or sym,
                "market": "KOSPI" if sym.endswith(".KS") else "KOSDAQ",
                "market_cap": safe_float(
                    x.get("intradayMarketCap", x.get("marketCap", np.nan))
                ),
            }
        )

    df = pd.DataFrame(rows).drop_duplicates("ticker")
    if df.empty:
        return df
    return (
        df.sort_values("market_cap", ascending=False, na_position="last")
        .head(n)
        .reset_index(drop=True)
    )


def download_chunks(tickers, start_str, end_str, chunk_size=75):
    frames = []
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        for attempt in range(3):
            try:
                raw = yf.download(
                    chunk,
                    start=start_str,
                    end=end_str,
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                    group_by="ticker",
                )
                if raw is not None and not raw.empty:
                    frames.append(raw)
                    break
            except Exception as e:
                print(f"[청크 다운로드 재시도 {attempt+1}/3] {e}")
            time.sleep(1.5)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1) if len(frames) > 1 else frames[0]


def extract_stock_df(raw, ticker):
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker not in raw.columns.get_level_values(0):
                return None
            df = raw[ticker].copy()
        else:
            df = raw.copy()
        df.columns = [str(c).lower() for c in df.columns]
        req = ["open", "high", "low", "close", "volume"]
        if not all(c in df.columns for c in req):
            return None
        for c in req:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["close", "volume"])
    except Exception:
        return None


def main():
    kospi = get_top("KSC", "KOSPI", KOSPI_COUNT)
    kosdaq = get_top("KOE", "KOSDAQ", KOSDAQ_COUNT)
    universe = (
        pd.concat([kospi, kosdaq], ignore_index=True)
        .drop_duplicates("ticker")
        .reset_index(drop=True)
    )

    if len(universe) < 50:
        raise RuntimeError(f"유니버스 종목 수 부족: {len(universe)}")

    name_cache = load_names_cache()
    name_cache = fetch_korean_names(universe["ticker"].tolist(), name_cache)
    universe["name"] = [
        resolve_kr_name(t, fn, name_cache)
        for t, fn in zip(universe["ticker"], universe["raw_name"])
    ]

    end_dt = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start_dt = end_dt - pd.Timedelta(days=LOOKBACK_DAYS)
    raw = download_chunks(
        universe["ticker"].tolist(),
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
    )
    if raw.empty:
        raise RuntimeError("주가 데이터를 다운로드하지 못했습니다.")

    records = []
    for _, row in universe.iterrows():
        t = row["ticker"]
        d = extract_stock_df(raw, t)
        if d is None or len(d) < MIN_HISTORY:
            continue

        c = d["close"]
        h = d["high"]
        l = d["low"]
        v = d["volume"]

        price = float(c.iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        rsi14 = float(rsi(c).iloc[-1])

        ret1 = get_ret(c, 1)
        ret5 = get_ret(c, 5)
        ret20 = get_ret(c, 20)

        tv = c * v
        tv5 = float(tv.tail(5).mean())
        tv20 = float(tv.tail(20).mean())
        tv_ratio = tv5 / tv20 if tv20 > 0 else np.nan

        # OBV 및 최근 10일 기울기
        direction = np.sign(c.diff().fillna(0))
        obv = (direction * v).cumsum()
        obv_10 = obv.tail(10).values
        obv_slope_10 = (
            float((obv_10[-1] - obv_10[0]) / (abs(obv_10[0]) + 1.0))
            if len(obv_10) == 10
            else np.nan
        )

        # 일중 종가 위치(CLV): -1(저가 마감) ~ +1(고가 마감), 최근 5일 평균
        hl_range = (h - l).replace(0, np.nan)
        clv = (((c - l) - (h - c)) / hl_range).fillna(0.0)
        clv5 = float(clv.tail(5).mean())

        # ATR 수축률 (최근 5일 평균 ATR / 최근 20일 평균 ATR)
        atr_series = atr(d)
        atr5 = float(atr_series.tail(5).mean())
        atr20 = float(atr_series.tail(20).mean())
        atr_contraction = atr5 / atr20 if atr20 > 0 else np.nan

        vol20 = float(c.pct_change().tail(20).std() * 100.0)
        ma20_gap = (price / ma20 - 1.0) * 100.0 if ma20 > 0 else np.nan
        ma60_above = 1 if price >= ma60 else 0
        ma20_above_ma60 = 1 if ma20 >= ma60 else 0

        records.append(
            {
                "analysis_date": d.index[-1].strftime("%Y-%m-%d"),
                "ticker": t,
                "name": row["name"],
                "market": row["market"],
                "price": price,
                "ret1": ret1,
                "ret5": ret5,
                "ret20": ret20,
                "rsi14": rsi14,
                "tv_ratio": tv_ratio,
                "obv_slope_10": obv_slope_10,
                "clv5": clv5,
                "atr_contraction": atr_contraction,
                "vol20": vol20,
                "ma20_gap": ma20_gap,
                "ma60_above": ma60_above,
                "ma20_above_ma60": ma20_above_ma60,
                "avg_tv20_억": tv20 / 1e8,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("지표 계산 가능 종목이 없습니다.")

    # 1. 사전 하드필터: 이미 급등/과열되었거나 중기 추세 훼손/유동성 부족 종목 제외
    cond = (
        (df["ret5"] < 8.0)
        & (df["ret20"] < 15.0)
        & (df["ret1"] > -5.0)
        & (df["rsi14"] < 68.0)
        & (df["ma60_above"] == 1)
        & (df["avg_tv20_억"] >= 10.0)
    )
    cand = df[cond].copy().dropna(
        subset=["tv_ratio", "obv_slope_10", "clv5", "atr_contraction", "vol20", "ma20_gap"]
    )
    if cand.empty:
        raise RuntimeError("필터 통과 후보가 없습니다.")

    # 2. 수급-가격 괴리 지표: 거래대금 비율 / (|5일 수익률| + 1)
    cand["flow_price_ratio"] = cand["tv_ratio"] / (cand["ret5"].abs() + 1.0)

    # 3. 4개 팩터 점수 산출 (100점 만점)
    s_flow = (
        pct_rank(cand["tv_ratio"]) * 0.20
        + pct_rank(cand["flow_price_ratio"]) * 0.15
    )  # 35점

    s_accum = (
        pct_rank(cand["obv_slope_10"]) * 0.15
        + pct_rank(cand["clv5"]) * 0.10
    )  # 25점

    # 변동성 수축: atr_contraction과 vol20이 낮을수록 높은 점수
    s_squeeze = (
        pct_rank(-cand["atr_contraction"]) * 0.15
        + pct_rank(-cand["vol20"]) * 0.10
    )  # 25점

    # 지지 안정성: 20일선 이격이 -2% ~ +4% 구간에 가까울수록 높은 점수 + 이평선 정배열 가점
    dist_penalty = (cand["ma20_gap"] - 1.5).abs()
    s_support = (
        pct_rank(-dist_penalty) * 0.10
        + np.where(cand["ma20_above_ma60"] == 1, 5.0, 0.0)
    )  # 15점

    cand["acc_score"] = (s_flow + s_accum + s_squeeze + s_support).round(1)
    cand["s_flow"] = s_flow.round(1)
    cand["s_accum"] = s_accum.round(1)
    cand["s_squeeze"] = s_squeeze.round(1)
    cand["s_support"] = s_support.round(1)

    ranked = cand.sort_values(
        ["acc_score", "tv_ratio", "obv_slope_10"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)

    top30 = ranked.head(TOP_N).copy()
    latest_date = top30["analysis_date"].iloc[0]

    # CSV 저장
    top30.to_csv(
        os.path.join(DATA_DIR, "latest_top30.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    hist_path = os.path.join(DATA_DIR, "history.csv")
    if os.path.exists(hist_path):
        old_hist = pd.read_csv(hist_path)
        old_hist = old_hist[old_hist["analysis_date"].astype(str) != str(latest_date)]
        all_hist = pd.concat([old_hist, top30], ignore_index=True)
    else:
        all_hist = top30.copy()
    all_hist.drop_duplicates(subset=["analysis_date", "ticker"], keep="last").to_csv(
        hist_path, index=False, encoding="utf-8-sig"
    )

    # 웹 대시보드용 JSON 저장
    payload = {
        "updated_at": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M KST"),
        "analysis_date": latest_date,
        "universe_count": int(len(df)),
        "candidate_count": int(len(cand)),
        "items": top30.to_dict(orient="records"),
    }
    with open(os.path.join(DATA_DIR, "latest.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"완료: {latest_date} 기준 TOP {len(top30)} 저장")


if __name__ == "__main__":
    main()
