# 広告ターゲティングに用いるLTV予測モデル

購買履歴から、顧客ごとの **翌月の購買確率** と **1年間のCLTV** を推定します。
推定は、Abeモデルの **階層ベイズ**(NumPyro / NUTS)です。

検証はダミーデータのみで行っています。実データでの精度は確認していません。

## モデル

| 要素 | 式 |
|---|---|
| 購買間隔の分布 | `G(t) = sigmoid(-a + b*t + k*z)`、`b > 0`。`G(0)` は即時の再購買の確率 |
| 顧客の離脱 | 寿命は指数分布(`mu` は1日あたりの離脱率) |
| 購買金額 | 顧客ごとの対数正規分布(ばらつき `omega` は全顧客共通) |
| 階層 | `a`, `log b`, `k`, `log mu`, `log m` が母集団の正規分布に従う |

`z` は各購買間隔の開始時点で決まる説明変数(ゲームプレイ時間を想定)です。

- 翌月購買確率: 最終購買から `r` 日間購買がない条件のもとで、30日以内に購買する確率(離脱を考慮)
- CLTV: 平均購買金額 × 365日間の購買回数の期待値(離脱、繰り返し購買、年率15%の割引を考慮)
- 今後の購買では、`z` が直近の値のまま続くと仮定します

## 使い方

`ltv_pred_Abe/` で実行します。

```bash
pip install -r requirements.txt
python -m pytest tests
python scripts/evaluate.py   # 15回の評価(2コアで1回あたり数分)
```

```python
from src.data_loader import AbeSimulator
from src.hierarchical import HierarchicalEstimator

df = AbeSimulator().simulate_population(n_users=300)
est = HierarchicalEstimator().fit(df)
print(est.diagnostics)   # r_hat、有効サンプル数、発散の割合
print(est.predict())     # 顧客ごとの事後平均と90%区間
```

### 入力(1行 = 1顧客)

| 列 | 内容 |
|---|---|
| `user_id` | 顧客ID |
| `intervals` | 購買間隔(日)のリスト |
| `playtimes` | 各間隔の `z`。`intervals` と同じ長さ |
| `recency` | 最終購買から打ち切りまでの日数 |
| `playtime_last` | 最終購買後の `z` |
| `expenditures` | 購買金額のリスト(正の値) |

観測開始は各顧客の初回購買です(`T = sum(intervals) + recency`)。

## 精度(ダミーデータ)

各条件5シード、顧客300人、観測365日。「真値」は各顧客の本当のパラメータで計算した予測値で、実際に発生した購買額ではありません。値は5シードの平均(最小〜最大)です。

| 条件 | CLTV合計 / 真値 | CLTV順位相関 | 翌月確率の平均絶対誤差 | CLTV 90%区間の被覆率 |
|---|---|---|---|---|
| 基本(モデルの仮定に近い) | 1.05 (1.01〜1.13) | 0.98 | 0.018 | 90% |
| ばらつき大 | 1.01 (0.90〜1.07) | 0.95 | 0.044 | 83% |
| 2つの顧客層が混在 | 0.80 (0.76〜0.85) | 0.96 | 0.032 | 81% |

参考: 顧客ごとのMAP推定では、CLTV合計 / 真値は順に 0.80、0.68、0.62 でした。

### 限界

- **性質の違う顧客層が混在すると、CLTVの合計を約20%過小に見積もります。** 層ごとに分けて推定するか、混合分布への拡張が必要です。
- 顧客ごとのパラメータの90%区間は信頼できません(`a` の被覆率は基本条件で59〜88%、`k` はほぼ100%)。
- 母集団平均の `k` は真値の0.5〜1.4倍と不安定です。
- 基本条件でも、CLTV合計が真値より13%高いシードがありました。

シードごとの結果は `ltv_pred_Abe/results/evaluation.jsonl` にあります。

## 構成(`ltv_pred_Abe/`)

| 場所 | 内容 |
|---|---|
| `src/hierarchical.py` | **階層ベイズ推定(本体)** |
| `src/abe_model.py`, `src/cltv_predictor.py` | 尤度、購買確率、CLTV |
| `src/data_loader.py` | ダミーデータ生成 |
| `src/map_estimator.py` | 顧客ごとのMAP推定(比較用) |
| `scripts/evaluate.py` | 精度評価 |
| `notebooks/` | 過去の検討(顧客ごとの推定) |
| `api/` | FastAPIの試作。通しでは動きません |
| `appendix/` | 過去の実験コード。式の誤りは未修正です |
