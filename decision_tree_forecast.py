#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
decision_tree_forecast.py
=========================
決定木 (Decision Tree) による S&P500 の 5営業日後リターン予測 +
過去軌道のウォークフォワード予測 + ブートストラップ型モンテカルロ
（ゴルトンボード風「ボール落とし」）による将来パスシミュレーション。

設計思想
--------
1. ミクロ指標 (Fama-French 5 ファクター) とマクロ指標 (VIX・金利・ドル指数・
   原油・金) + テクニカル特徴量を説明変数とする。
2. TimeSeriesSplit + GridSearchCV で「一番うまくいく決定木」を探索する。
3. ウォークフォワードで「これまでその指標がしてきた軌道」を予測し、
   実際の軌道と比較する（バックテスト）。
4. 将来 5 日のシミュレーションは、決定木の点予測を中心 (ドリフト) に、
   過去の残差 = 経験分布から独立に「ボールを落とす」ように復元抽出し、
   過去の分布が将来にも再現されるようにする。
   → 過去と未来は連続だが、各ドローは独立 (i.i.d. ブートストラップ)。

使い方
------
    pip install -r requirements.txt
    python decision_tree_forecast.py                 # ライブデータ (yfinance + FF5)
    python decision_tree_forecast.py --synthetic     # 合成データでロジック検証
    python decision_tree_forecast.py --horizon 5 --n-sims 2000

出力
----
    output/
        backtest_trajectory.png   過去軌道の予測 vs 実際
        simulation_fan.png        将来5日のファンチャート (ボール落とし)
        return_distribution.png   過去分布 vs シミュレーション分布
        feature_importance.png    決定木の特徴量重要度
        predictions.csv           ウォークフォワード予測の明細
        summary.txt               モデル・予測サマリー
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

OUTPUT_DIR = "output"
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# 1. データ取得
# ----------------------------------------------------------------------
MACRO_TICKERS = {
    "^GSPC": "spx",      # S&P500 (ターゲット)
    "^VIX": "vix",       # 恐怖指数
    "^TNX": "us10y",     # 米10年金利
    "DX-Y.NYB": "dxy",   # ドル指数
    "GC=F": "gold",      # 金先物
    "CL=F": "oil",       # 原油先物
}


def fetch_live_data(start: str = "2010-01-01") -> pd.DataFrame:
    """yfinance からマクロ系列、Kenneth French Library から FF5 を取得して結合。"""
    import yfinance as yf

    frames = {}
    for ticker, name in MACRO_TICKERS.items():
        df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
        if df.empty:
            raise RuntimeError(f"{ticker} のダウンロードに失敗しました")
        close = df["Close"]
        if isinstance(close, pd.DataFrame):  # MultiIndex 対策
            close = close.iloc[:, 0]
        frames[name] = close
    data = pd.DataFrame(frames)

    # Fama-French 5 ファクター (日次, ミクロ・ファクター指標)
    try:
        import pandas_datareader.data as web

        ff = web.DataReader(
            "F-F_Research_Data_5_Factors_2x3_daily", "famafrench", start=start
        )[0]
        ff = ff / 100.0  # % → 小数
        ff.columns = [c.replace("-", "_").strip() for c in ff.columns]
        data = data.join(ff, how="left")
        print(f"  FF5 ファクター取得: {ff.shape[0]} 行")
    except Exception as e:
        print(f"  [警告] FF5 取得失敗 ({e}) — マクロ指標のみで続行します")

    data = data.ffill().dropna(subset=["spx"])
    return data


def generate_synthetic_data(n: int = 3000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """ネットワーク無し環境向けの合成データ (ロジック検証用)。

    S&P500 風: t分布のファットテール + GARCH 風ボラクラスタリングを持つ
    幾何ランダムウォーク。マクロ/ファクターはそれらしい相関を持たせる。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)

    # GARCH(1,1) 風ボラ
    vol = np.zeros(n)
    vol[0] = 0.01
    eps = rng.standard_t(df=5, size=n)
    for t in range(1, n):
        vol[t] = np.sqrt(1e-6 + 0.85 * vol[t - 1] ** 2 + 0.10 * (vol[t - 1] * eps[t - 1]) ** 2)
    ret = 0.0003 + vol * eps

    spx = 2000 * np.exp(np.cumsum(ret))
    vix = np.clip(12 + 600 * pd.Series(vol).rolling(5, min_periods=1).mean().values
                  + rng.normal(0, 1.5, n), 9, 90)
    us10y = np.clip(2 + np.cumsum(rng.normal(0, 0.02, n)), 0.3, 6)
    dxy = 95 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    gold = 1500 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, n)))
    oil = 70 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))

    mkt_rf = ret - 0.00005 + rng.normal(0, 0.001, n)
    data = pd.DataFrame(
        {
            "spx": spx, "vix": vix, "us10y": us10y, "dxy": dxy,
            "gold": gold, "oil": oil,
            "Mkt_RF": mkt_rf,
            "SMB": 0.2 * mkt_rf + rng.normal(0, 0.004, n),
            "HML": -0.1 * mkt_rf + rng.normal(0, 0.004, n),
            "RMW": rng.normal(0.0001, 0.003, n),
            "CMA": rng.normal(0.0001, 0.003, n),
            "RF": np.full(n, 0.00008),
        },
        index=dates,
    )
    return data


# ----------------------------------------------------------------------
# 2. 特徴量エンジニアリング
# ----------------------------------------------------------------------
def build_features(data: pd.DataFrame, horizon: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    """説明変数 X と、horizon 営業日後の累積リターン y を作る。

    リーク防止: 全特徴量は t 時点までの情報のみ。y は t→t+horizon。
    """
    px = data["spx"]
    ret1 = px.pct_change()

    f = pd.DataFrame(index=data.index)

    # --- テクニカル (価格由来) ---
    for lag in (1, 2, 3, 5, 10):
        f[f"ret_{lag}d"] = px.pct_change(lag)
    f["vol_5d"] = ret1.rolling(5).std()
    f["vol_21d"] = ret1.rolling(21).std()
    f["ma_gap_21d"] = px / px.rolling(21).mean() - 1
    f["ma_gap_63d"] = px / px.rolling(63).mean() - 1
    # RSI(14)
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-12))

    # --- マクロ ---
    f["vix"] = data["vix"]
    f["vix_chg_5d"] = data["vix"].pct_change(5)
    f["us10y"] = data["us10y"]
    f["us10y_chg_5d"] = data["us10y"].diff(5)
    f["dxy_ret_5d"] = data["dxy"].pct_change(5)
    f["gold_ret_5d"] = data["gold"].pct_change(5)
    f["oil_ret_5d"] = data["oil"].pct_change(5)

    # --- ミクロ (FF5 ファクター: 当日と5日累積) ---
    for c in ("Mkt_RF", "SMB", "HML", "RMW", "CMA"):
        if c in data.columns:
            f[f"{c.lower()}"] = data[c]
            f[f"{c.lower()}_5d"] = data[c].rolling(5).sum()

    # --- ターゲット: 5営業日後の累積リターン ---
    y = px.shift(-horizon) / px - 1
    y.name = f"fwd_ret_{horizon}d"

    valid = f.dropna().index.intersection(y.dropna().index)
    return f.loc[valid], y.loc[valid]


# ----------------------------------------------------------------------
# 3. 決定木のチューニング (一番うまくいく木を探す)
# ----------------------------------------------------------------------
PARAM_GRID = {
    "max_depth": [2, 3, 4, 5, 6, 8],
    "min_samples_leaf": [20, 50, 100, 200],
    "min_samples_split": [40, 100],
}


def tune_tree(X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """TimeSeriesSplit で過学習を抑えつつ最良の決定木を探索。"""
    cv = TimeSeriesSplit(n_splits=5)
    gs = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        PARAM_GRID,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    gs.fit(X, y)
    return gs


# ----------------------------------------------------------------------
# 4. ウォークフォワード・バックテスト (過去軌道の予測)
# ----------------------------------------------------------------------
@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # date, y_true, y_pred
    residuals: np.ndarray      # y_true - y_pred (ボール落とし用の経験分布)
    mae: float
    r2: float
    hit_rate: float


def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    best_params: dict,
    n_test: int = 500,
    refit_every: int = 21,
) -> BacktestResult:
    """直近 n_test 日をウォークフォワードで予測 (refit_every 日ごとに再学習)。"""
    idx = X.index
    start = len(X) - n_test
    preds = np.full(n_test, np.nan)
    model = None
    for i in range(n_test):
        t = start + i
        if model is None or i % refit_every == 0:
            model = DecisionTreeRegressor(random_state=RANDOM_STATE, **best_params)
            model.fit(X.iloc[:t], y.iloc[:t])
        preds[i] = model.predict(X.iloc[t : t + 1])[0]

    out = pd.DataFrame(
        {"y_true": y.iloc[start:].values, "y_pred": preds}, index=idx[start:]
    )
    resid = out["y_true"].values - out["y_pred"].values
    hit = float(np.mean(np.sign(out["y_true"]) == np.sign(out["y_pred"])))
    return BacktestResult(
        predictions=out,
        residuals=resid,
        mae=float(mean_absolute_error(out["y_true"], out["y_pred"])),
        r2=float(r2_score(out["y_true"], out["y_pred"])),
        hit_rate=hit,
    )


# ----------------------------------------------------------------------
# 5. ゴルトンボード風モンテカルロ (ボール落とし)
# ----------------------------------------------------------------------
def galton_simulation(
    last_price: float,
    point_forecast: float,
    residuals: np.ndarray,
    daily_returns: np.ndarray,
    horizon: int = 5,
    n_sims: int = 2000,
    seed: int = RANDOM_STATE,
) -> np.ndarray:
    """過去の経験分布から「上からボールを落とす」ように将来パスを生成する。

    - 中心 (ドリフト): 決定木の点予測を horizon 日に等配分
    - ばらつき: 過去の日次リターンの偏差 (経験分布) から i.i.d. 復元抽出
      → ヒストグラムを再現するゴルトンボードのイメージ。
      過去と未来は価格として連続だが、各ドローは過去と独立。

    Returns: (n_sims, horizon+1) の価格パス行列 (列0 = 現在価格)
    """
    rng = np.random.default_rng(seed)
    drift = (1 + point_forecast) ** (1 / horizon) - 1  # 日次ドリフト

    # ボールの「跳ね」: 過去日次リターンの中心化偏差 = 経験分布
    shocks_pool = daily_returns - np.mean(daily_returns)

    # 各ボール (パス) について horizon 回ピンに当てて落とす
    draws = rng.choice(shocks_pool, size=(n_sims, horizon), replace=True)
    step_returns = drift + draws
    paths = last_price * np.cumprod(1 + step_returns, axis=1)
    return np.hstack([np.full((n_sims, 1), last_price), paths])


# ----------------------------------------------------------------------
# 6. 可視化
# ----------------------------------------------------------------------
def plot_backtest(bt: BacktestResult, horizon: int, path: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    p = bt.predictions
    axes[0].plot(p.index, p["y_true"] * 100, label="実際の5日後リターン", lw=1, alpha=0.8)
    axes[0].plot(p.index, p["y_pred"] * 100, label="決定木の予測", lw=1.2)
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[0].set_ylabel(f"{horizon}日後リターン (%)")
    axes[0].set_title(
        f"ウォークフォワード予測 vs 実際  (MAE={bt.mae*100:.2f}%, 方向一致率={bt.hit_rate*100:.1f}%)"
    )
    axes[0].legend()

    axes[1].plot(p.index, (p["y_true"].cumsum()) * 100, label="実際 (累積)", lw=1.2)
    axes[1].plot(p.index, (p["y_pred"].cumsum()) * 100, label="予測 (累積)", lw=1.2)
    axes[1].set_ylabel("累積 (%)")
    axes[1].set_title("軌道の比較 (予測リターンの累積 vs 実際)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fan(paths: np.ndarray, hist_prices: pd.Series, point_fc: float, path: str) -> None:
    horizon = paths.shape[1] - 1
    fig, ax = plt.subplots(figsize=(12, 6))
    tail = hist_prices.iloc[-60:]
    ax.plot(range(-len(tail) + 1, 1), tail.values, color="black", lw=1.5, label="実績 (直近60日)")

    x = range(0, horizon + 1)
    qs = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(x, qs[0], qs[4], alpha=0.15, color="tab:blue", label="5–95%")
    ax.fill_between(x, qs[1], qs[3], alpha=0.30, color="tab:blue", label="25–75%")
    ax.plot(x, qs[2], color="tab:blue", lw=2, label="中央値")
    # ボールのサンプル軌道
    for i in range(min(30, len(paths))):
        ax.plot(x, paths[i], color="tab:orange", alpha=0.15, lw=0.6)
    exp_price = hist_prices.iloc[-1] * (1 + point_fc)
    ax.scatter([horizon], [exp_price], color="red", zorder=5,
               label=f"決定木の点予測 ({point_fc*100:+.2f}%)")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("営業日 (0 = 現在)")
    ax.set_ylabel("価格")
    ax.set_title(f"将来{horizon}日のシミュレーション (経験分布ブートストラップ = ボール落とし {len(paths)}個)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_distribution(paths: np.ndarray, daily_returns: np.ndarray,
                      horizon: int, path: str) -> None:
    """過去の分布と、シミュレーションが再現した分布の比較 (ゴルトンボードの検証)。"""
    sim_h_ret = paths[:, -1] / paths[:, 0] - 1
    # 過去の重複5日リターン
    px_ret = pd.Series(daily_returns)
    hist_h_ret = (1 + px_ret).rolling(horizon).apply(np.prod, raw=True).dropna() - 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(daily_returns * 100, bins=80, density=True, alpha=0.6, color="gray")
    axes[0].set_title("過去の日次リターン分布 (ボールの跳ねの元)")
    axes[0].set_xlabel("%")

    axes[1].hist(hist_h_ret * 100, bins=80, density=True, alpha=0.5,
                 color="gray", label=f"過去の{horizon}日リターン")
    axes[1].hist(sim_h_ret * 100, bins=80, density=True, alpha=0.5,
                 color="tab:blue", label="シミュレーション")
    axes[1].set_title(f"{horizon}日リターン: 過去 vs シミュレーション")
    axes[1].set_xlabel("%")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(model: DecisionTreeRegressor, feature_names: list[str], path: str) -> None:
    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp[imp > 0].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(imp))))
    imp.plot.barh(ax=ax, color="tab:green")
    ax.set_title("決定木の特徴量重要度")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# 7. メイン
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="決定木による5日後予測 + ボール落としシミュレーション")
    ap.add_argument("--synthetic", action="store_true", help="合成データでロジック検証")
    ap.add_argument("--horizon", type=int, default=5, help="予測ホライズン (営業日)")
    ap.add_argument("--n-sims", type=int, default=2000, help="ボール (パス) の数")
    ap.add_argument("--n-test", type=int, default=500, help="バックテスト日数")
    ap.add_argument("--start", type=str, default="2010-01-01", help="データ開始日")
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 日本語フォント (無ければ警告だけ出て英数字は表示される)
    plt.rcParams["font.family"] = ["IPAexGothic", "Hiragino Sans", "Yu Gothic",
                                   "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    print("[1/5] データ取得 ...")
    if args.synthetic:
        data = generate_synthetic_data()
        print(f"  合成データ: {data.shape[0]} 行")
    else:
        data = fetch_live_data(start=args.start)
        print(f"  ライブデータ: {data.shape[0]} 行 ({data.index.min():%Y-%m-%d} – {data.index.max():%Y-%m-%d})")

    print("[2/5] 特徴量構築 ...")
    X, y = build_features(data, horizon=args.horizon)
    print(f"  X: {X.shape}, y: {y.shape}")

    print("[3/5] 決定木チューニング (TimeSeriesSplit + GridSearch) ...")
    gs = tune_tree(X, y)
    best = gs.best_params_
    print(f"  最良パラメータ: {best}  (CV MAE={-gs.best_score_*100:.3f}%)")

    print("[4/5] ウォークフォワード・バックテスト ...")
    n_test = min(args.n_test, len(X) // 3)
    bt = walk_forward_backtest(X, y, best, n_test=n_test)
    print(f"  MAE={bt.mae*100:.3f}%  R2={bt.r2:.3f}  方向一致率={bt.hit_rate*100:.1f}%")

    # 全データで最終モデルを学習し、最新時点の5日後を予測
    final_model = DecisionTreeRegressor(random_state=RANDOM_STATE, **best)
    final_model.fit(X, y)
    x_latest = X.iloc[[-1]]
    point_fc = float(final_model.predict(x_latest)[0])
    last_price = float(data["spx"].loc[X.index[-1]])
    print(f"  最新時点 ({X.index[-1]:%Y-%m-%d}) の{args.horizon}日後予測: {point_fc*100:+.2f}%")

    print("[5/5] ボール落としシミュレーション ...")
    daily_ret = data["spx"].pct_change().dropna().values
    paths = galton_simulation(
        last_price, point_fc, bt.residuals, daily_ret,
        horizon=args.horizon, n_sims=args.n_sims,
    )
    sim_final = paths[:, -1] / last_price - 1
    q = np.percentile(sim_final, [5, 25, 50, 75, 95])
    print(f"  {args.horizon}日後リターン分布: 5%={q[0]*100:+.2f}%  50%={q[2]*100:+.2f}%  95%={q[4]*100:+.2f}%")

    # ---- 出力 ----
    plot_backtest(bt, args.horizon, f"{OUTPUT_DIR}/backtest_trajectory.png")
    plot_fan(paths, data["spx"].loc[: X.index[-1]], point_fc, f"{OUTPUT_DIR}/simulation_fan.png")
    plot_distribution(paths, daily_ret, args.horizon, f"{OUTPUT_DIR}/return_distribution.png")
    plot_importance(final_model, list(X.columns), f"{OUTPUT_DIR}/feature_importance.png")
    bt.predictions.to_csv(f"{OUTPUT_DIR}/predictions.csv", encoding="utf-8-sig")

    with open(f"{OUTPUT_DIR}/summary.txt", "w", encoding="utf-8") as fh:
        fh.write("決定木 5日後予測 サマリー\n")
        fh.write("=" * 40 + "\n")
        fh.write(f"データ: {'合成' if args.synthetic else 'ライブ'} / {len(data)} 行\n")
        fh.write(f"最良パラメータ: {best}\n")
        fh.write(f"CV MAE: {-gs.best_score_*100:.3f}%\n")
        fh.write(f"バックテスト ({n_test}日): MAE={bt.mae*100:.3f}%  R2={bt.r2:.3f}  "
                 f"方向一致率={bt.hit_rate*100:.1f}%\n")
        fh.write(f"最新時点の点予測 ({args.horizon}日後): {point_fc*100:+.2f}%\n")
        fh.write(f"シミュレーション分位 (5/25/50/75/95%): "
                 + " / ".join(f"{v*100:+.2f}%" for v in q) + "\n")
    print(f"\n完了。output/ に図表とサマリーを保存しました。")


if __name__ == "__main__":
    main()
