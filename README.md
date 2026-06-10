# decision-tree-forecast

決定木 (Decision Tree) による S&P500 の **5営業日後リターン予測** と、
過去の経験分布から「上からボールを落とす」ように将来パスを再現する
**ゴルトンボード風モンテカルロ・シミュレーション** のスクリプトです。

## コンセプト

1. **ミクロ＋マクロ特徴量** — Fama-French 5 ファクター (ミクロ) と、VIX・米10年金利・ドル指数・金・原油 (マクロ)、価格由来のテクニカル指標を説明変数にします。
2. **一番うまくいく決定木** — `TimeSeriesSplit` + `GridSearchCV` で深さ・葉サイズをチューニングし、時系列リークなしで最良の木を選びます。
3. **過去軌道の予測 (バックテスト)** — ウォークフォワード方式（約1か月ごとに再学習）で、これまで指標がたどってきた軌道を予測し、実際と比較します。
4. **ボール落としシミュレーション** — 将来5日は、決定木の点予測をドリフト（中心）に、過去の日次リターンの経験分布から i.i.d. で復元抽出したショックを加えてパスを生成します。過去と未来は価格として連続ですが、各ドローは過去と独立で、過去の分布が将来の分布として再現されます（ゴルトンボードのイメージ）。

## 使い方

```bash
pip install -r requirements.txt

# 本番: yfinance + Kenneth French Library からライブデータ取得
python decision_tree_forecast.py

# オプション
python decision_tree_forecast.py --horizon 5 --n-sims 2000 --n-test 500 --start 2010-01-01

# ネットワークが無い環境でのロジック検証 (合成データ)
python decision_tree_forecast.py --synthetic
```

## 出力 (`output/`)

| ファイル | 内容 |
|---|---|
| `backtest_trajectory.png` | ウォークフォワード予測 vs 実際の5日後リターン・軌道比較 |
| `simulation_fan.png` | 将来5日のファンチャート（分位帯 + サンプルパス + 点予測） |
| `return_distribution.png` | 過去の分布 vs シミュレーションが再現した分布 |
| `feature_importance.png` | 決定木の特徴量重要度 |
| `predictions.csv` | ウォークフォワード予測の明細 |
| `summary.txt` | モデル・予測のサマリー |

## 構成

- **データ取得** — `fetch_live_data()` (yfinance + FF5) / `generate_synthetic_data()` (フォールバック)
- **特徴量** — リターンラグ、ボラティリティ、移動平均乖離、RSI、VIX、金利、ドル指数、金、原油、FF5 (当日 + 5日累積)
- **モデル** — `DecisionTreeRegressor` を `TimeSeriesSplit(5)` の MAE 基準でグリッドサーチ
- **シミュレーション** — `galton_simulation()`: ドリフト = 点予測の等配分、ショック = 過去日次リターンの中心化偏差からのブートストラップ

## 注意

本スクリプトは研究・教育目的です。投資助言ではなく、将来の運用成果を保証するものではありません。
