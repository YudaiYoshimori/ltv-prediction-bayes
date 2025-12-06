# 平均金額の期待値
def calculate_expected_value(log_m, omega_sq):
    """
    平均購買額の期待値を計算する関数。

    Args:
        log_m (float): 対数購買額の平均。
        omega_sq (float): 対数購買額の分散。

    
    Returns:
        float: 平均購買額の期待値。
    """
    expected_value = np.exp(log_m + (omega_sq / 2))

    return expected_value  

# 購買回数の期待値
def calculate_purchase_count(a, b, mu, w=365):
    """
    生存確率を計算する関数。

    Args:
        a (float): 購買のパラメータa。
        b (float): 購買のパラメータb。
        mu (float): 離脱率
        w (float): 購買期間
    
    Returns:
        float: 生存確率の値。
    """
    R = np.exp(-mu * t) * 100

    return R      

# 生存確率
def calculate_survival_probability(mu, t=100):
    """
    生存確率を計算する関数。

    Args:
        mu (float): 離脱率
        t (float): 生存期間
    
    Returns:
        float: 生存確率の値。
    """
    R = np.exp(-mu * t) * 100

    return R   

# cyclicity
def calculate_cyclicity(a, b, d=0.9):
    """
    cyclicityを計算する関数。

    Args:
        a (float): 購買のパラメータa。
        b (float): 購買のパラメータb。
        d (float): 確率 (デフォルトは0.9)。
    
    Returns:
        float: cyclicityの値。
    """
    # 次回購買がdの確率で発生する時間cを計算
    # 解くべき方程式は P(t) = d つまり 1 - exp(-a + b * t) = d
    c = (np.log(1 / (1 - d)) + a) / b

    # 平均購買間隔で規準化
    k = c / (a / b)

    # cyclicityを計算
    cyclicity = k - 1

    return cyclicity

# cltv
def calculate_cltv(a, b, mu, log_m, omega_sq, dis_rate=0.15):
    """
    cyclicityを計算する関数。

    Args:
        a (float): 購買のパラメータa。
        b (float): 購買のパラメータb。
        d (float): 確率 (デフォルトは0.9)。
    
    Returns:
        float: cyclicityの値。
    """
    # パラメータ m を計算 (log_m の逆算)
    m = np.exp(log_m)
    # 割引項の計算
    delta = np.log(1 + dis_rate)

    # cltvの計算
    cltv = (b / a) * m * np.exp(omega_sq / 2) / (mu + delta)

    return cltv