# 広告ターゲティングに用いるLTV予測モデル
## 概要
本プロジェクトは、Zero-Inflated モデル (ZILN/ZIE) を用いて、顧客ごとのライフタイムバリュー (LTV) を予測するための実装です。
購買データは0が多く含まれることから、通常の回帰では分布にフィットしづらい問題があるため、Googleが提唱する ゼロ過剰分布 (Zero-Inflated Distribution) を導入しています。

## データ構成
入力データは顧客ごとの購買履歴と属性情報を用います。
例として以下のカラムを含む構造を想定しています。

- CustomerID: 顧客ID（識別用、学習では除外）
- InvoiceDate: 購入日 (2010/12/01〜2011/12/01)
- StockCode: 商品ID
- Description: 商品説明
- UnitPrice: 商品単価
- Quantity: 購入数
- Country: 顧客の居住エリア

派生変数として以下を生成します。
- Revenue = UnitPrice * Quantity （売上）
- 日次集計特徴量 = 購入金額、カテゴリ数、購入回数
- 固定特徴量 = 平均単価、総購入数、カテゴリ多様性、居住エリアなど

## データ前処理
1. 購入履歴の集計
data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'])
data['Revenue'] = data['UnitPrice'] * data['Quantity']

time_series = data.groupby(['CustomerID', data['InvoiceDate'].dt.to_period('D')]).agg({
    'Revenue': 'sum',
    'StockCode': 'nunique',
    'Quantity': 'sum'
}).reset_index()

time_series.columns = ['CustomerID', 'InvoiceDate', 'DailyRevenue', 'DailyUniqueStockCodes', 'DailyQuantity']
time_series['InvoiceDate'] = time_series['InvoiceDate'].dt.to_timestamp()

2. 時系列長の統一（ゼロ埋めパディング）
全顧客について、分析対象期間を共通化。
購買のない日は [0, 0, 0] で埋める。

from tensorflow.keras.preprocessing.sequence import pad_sequences

lstm_input = time_series.groupby('CustomerID').apply(
    lambda g: g[['DailyRevenue', 'DailyUniqueStockCodes', 'DailyQuantity']].values
).reset_index(name='time_series_data')

padded_time_series = pad_sequences(
    lstm_input['time_series_data'], padding='pre', dtype='float32'
)

3. 固定データの作成
customer_features = data.groupby('CustomerID').agg({
    'UnitPrice': 'mean',
    'Quantity': 'sum',
    'StockCode': 'nunique',
    'Country': 'first'
}).reset_index()

4. 学習データとテストデータの分割

2011/09/30以前 → 学習
2011/10/01以降 → テスト

ltv_target_date = pd.Timestamp("2011-10-01")
train_time_series = time_series[time_series['InvoiceDate'] < ltv_target_date]
test_time_series  = time_series[time_series['InvoiceDate'] >= ltv_target_date]

## モデル設計
1. 入力
時系列入力 (LSTM): 顧客の日次購買履歴
固定入力 (MLP): 顧客属性・購買特性

2. ネットワーク構造
LSTM分岐
LSTM(128次元)で時系列特徴を抽出。
MLP分岐
Dense(128, ReLU)で静的特徴を抽出。
Self-Attention機構
時系列埋め込みと静的埋め込みを結合し、依存関係をモデリング。
全結合層
Dense(64, ReLU) → Dense(32, ReLU)
出力層
ZILN/ZIE損失に対応する3つのパラメータ (p, μ, σ) または (p, λ)

損失関数
Zero-Inflated Lognormal (ZILN)
def ziln_loss(y_true, y_pred):
    p = tf.keras.activations.sigmoid(y_pred[:, 0])      # 再購入確率
    mu = y_pred[:, 1]                                   # 対数正規分布の平均
    sigma = tf.keras.activations.softplus(y_pred[:, 2]) # 標準偏差

    zero_loss = -tf.math.log(1 - p) * tf.cast(y_true == 0, tf.float32)
    lognormal_loss = -tf.math.log(p) + \
        (tf.math.log(y_true + 1e-6) - mu)**2 / (2 * sigma**2) + \
        tf.math.log(sigma) + tf.math.log(y_true + 1e-6)
    positive_loss = lognormal_loss * tf.cast(y_true > 0, tf.float32)

    return tf.reduce_mean(zero_loss + positive_loss)

Zero-Inflated Exponential (ZIE) — 代替版
def zie_loss(y_true, y_pred):
    p = tf.clip_by_value(tf.keras.activations.sigmoid(y_pred[:, 0]), 1e-6, 1-1e-6)
    lambda_ = tf.keras.activations.softplus(y_pred[:, 1]) + 1e-6

    zero_loss = -tf.math.log(1 - p) * tf.cast(y_true == 0, tf.float32)
    exponential_loss = -tf.math.log(p) + lambda_ * y_true - tf.math.log(lambda_)
    positive_loss = exponential_loss * tf.cast(y_true > 0, tf.float32)

    return tf.reduce_mean(zero_loss + positive_loss)

## 評価指標

MAE (平均絶対誤差): 予測と実際のLTVの誤差を測定。
損失値 (ZILN/ZIE): ゼロ過剰分布に基づく適合度を測定。
Gini係数: LTVのランキング精度を評価。

## まとめ
0の多い購買データに適した ゼロ過剰分布を導入。
LSTM + MLP + Self-Attention によるハイブリッドモデルを構築。
ZILN/ZIE損失関数を実装し、従来のMSEでは捉えきれない分布特性を反映。
評価指標として MAE, Gini係数 を利用し、ランキング精度まで確認可能。

## 今後の拡張

テキスト特徴量 (商品説明) を BERT などの埋め込みで追加。
属性データを強化し、国・地域別の差異をモデリング。
潜在顧客クラスタリングとの組み合わせ。
