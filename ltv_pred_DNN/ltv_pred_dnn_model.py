def dnn_model(time_series_shape, static_shape):
    # 時系列データ用のLSTMブランチ　…時系列情報のembedding
    lstm_input = layers.Input(shape=time_series_shape, name="time_series_input")
    x1 = layers.LSTM(128, return_sequences=True)(lstm_input)

    # 固定データ用のMLPブランチ …固定情報のembedding
    mlp_input = layers.Input(shape=static_shape, name="static_input")
    x2 = layers.Dense(128, activation="relu")(mlp_input)
    x2 = layers.Lambda(lambda x: tf.expand_dims(x, axis=1))(x2)  # Lambdaを使用

    # 結合
    combined = layers.concatenate([x1, x2], axis=1)

    # Self-Attention（KerasのMultiHeadAttentionを使用）…固定情報と時系列情報の相関性を考慮
    attention_output = layers.MultiHeadAttention(num_heads=4, key_dim=128)(combined, combined)
    pooled_output = layers.GlobalAveragePooling1D()(attention_output)

    # Dense（全結合）層の追加（128次元⇒64次元⇒32次元）…追加の非線形変換
    dense_output_1 = layers.Dense(64, activation="relu", name="dense_1")(pooled_output)
    dense_output_2 = layers.Dense(32, activation="relu", name="dense_2")(dense_output_1)

    # 出力層
    output = layers.Dense(1, activation="relu", name="output")(dense_output_2)

    # モデル作成
    model = models.Model(inputs=[lstm_input, mlp_input], outputs=output) # 単一のアウトプット(平均値)を出力するとき
    return model

# モデル構築(訓練データのリスト形状に合わせる)
time_series_shape = (243, 4)  # 時系列データの形状（検証日数×特徴量の数）
static_shape = (5,)  # 固定データの形状（特徴量の数）
model = dnn_model(time_series_shape, static_shape)

# モデルの確認
model.summary()