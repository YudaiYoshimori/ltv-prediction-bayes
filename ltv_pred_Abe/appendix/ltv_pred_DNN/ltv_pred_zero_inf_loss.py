# ゼロ過剰対数正規分布
def ziln_loss(y_true, y_pred):
    """
    ZILN損失関数を単一出力のモデルに適用する。
    y_pred: モデルの出力（スカラー値、予測LTV）
    """
    # 再購入確率 p を推定
    p = tf.keras.activations.sigmoid(y_pred + 1e-6)  # pは予測LTVの一部から導出（単純化）
    
    # 対数正規分布の mu（平均）と sigma（標準偏差）を計算
    mu = tf.math.log(y_pred + 1e-6)  # LTVの予測値に基づく平均
    sigma = tf.keras.activations.softplus(y_pred)  # LTVの分散を推定
    
    # y_trueが0（再購入しない場合）
    zero_loss = -tf.math.log(1 - p) * tf.cast(y_true == 0, tf.float32)

    # y_trueが正（再購入する場合）
    lognormal_loss = -tf.math.log(p) + (tf.math.log(y_true) - mu)**2 / (2 * sigma**2) + tf.math.log(sigma) + tf.math.log(y_true)
    positive_loss = lognormal_loss * tf.cast(y_true > 0, tf.float32)

    return tf.reduce_mean(zero_loss + positive_loss)

# ゼロ過剰指数分布
def zie_loss(y_true, y_pred):
    """
    Zero-Inflated Exponential (ZIE) 損失関数。
    y_pred: モデルの出力（スカラー値、予測LTV）
    """
    # 再購入確率 p を推定
    p = tf.clip_by_value(tf.keras.activations.sigmoid(y_pred), 1e-6, 1 - 1e-6)

    # レートパラメータ λ を計算
    lambda_ = tf.keras.activations.softplus(y_pred) + 1e-6

    # y_trueが0（再購入しない場合）の損失
    zero_loss = -tf.math.log(1 - p) * tf.cast(y_true == 0, tf.float32)

    # y_trueが正（再購入する場合）の損失
    exponential_loss = -tf.math.log(p) + lambda_ * y_true - tf.math.log(lambda_)
    positive_loss = exponential_loss * tf.cast(y_true > 0, tf.float32)

    # 損失の合計
    return tf.reduce_mean(zero_loss + positive_loss)