def calculate_cltv(mcmc_summary, discount_rate):
    """
    MCMCのパラメータを用いてCLTVを計算する関数
    cltv = (b/a)*m*(exp[(ω^2)/2])/(mu+δ)
    Args:
        mcmc (dict): MCMCのサマリ（例: mcmc.print_summary()の出力から取得
        discount_rate (float): 割引の年率
    Returns:
        float: 計算されたCLTV
    """
    # MCMCのサンプルからパラメータの平均値を取得
    samples = mcmc.get_samples()
    a = np.mean(samples['a'])
    b = np.mean(samples['b'])
    mu = np.mean(samples['mu'])
    log_m = np.mean(samples['log_m'])
    omega_sq = np.var(samples['mu'])  # 分散を計算
    
    # パラメータ m を計算 (log_m の逆算)
    m = np.exp(log_m)
    
    # 割引項の計算
    delta = np.log(1 + discount_rate)
    
    # CLTV の計算式
    cltv = abs(b / a) * m * np.exp(omega_sq / 2) / (mu + delta)
    
    return cltv