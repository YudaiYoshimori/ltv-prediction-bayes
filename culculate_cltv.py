def calculate_top_20_ltv(parameter_estimates, discount_rate=0.1):
    """
    各customer_idのLTVを計算し、Top20の顧客情報を返す関数。
    
    Args:
        parameter_estimates (dict): 各customer_idごとの推定パラメータが格納された辞書
        discount_rate (float): 割引の年率（デフォルトは10%）
    
    Returns:
        list: Top20の顧客情報を格納したリスト。各要素は辞書で、customer_id、パラメータ、LTVを含む。
    """
    # 各顧客のLTVを計算してリストに格納
    ltv_results = []
    
    for customer_id, params in parameter_estimates.items():
        # 各パラメータを取得
        a = params.get('a', None)
        b = params.get('b', None)
        mu = params.get('mu', None)
        log_m = params.get('log_m_k', None)
        omega_sq = params.get('omega_sq_k', None)
        
        # パラメータが不足している場合はスキップ
        if None in (a, b, mu, log_m, omega_sq):
            print(f"Missing parameters for customer_id {customer_id}. Skipping this customer.")
            continue
        
        # パラメータ m を計算 (log_m の逆算)
        M = np.exp(log_m)
        
        # 割引項の計算
        delta = np.log(1 + discount_rate)
        
        # CLTV の計算式
        cltv = abs(b / a) * M * np.exp(omega_sq / 2) / (mu + delta)
        
        # 結果をリストに追加
        ltv_results.append({
            'customer_id': customer_id,
            'a': a,
            'b': b,
            'mu': mu,
            'log_m': log_m,
            'omega_sq': omega_sq,
            'ltv': cltv
        })
    
    # LTVの値で降順にソートし、Top20を取得
    top_20_ltv = sorted(ltv_results, key=lambda x: x['ltv'], reverse=True)[:20]
    
    return top_20_ltv

top_20_customers = calculate_top_20_ltv(parameter_estimates, discount_rate=0.1)
for customer in top_20_customers:
    print(f"Customer ID: {customer['customer_id']}, LTV: {customer['ltv']}")
    print(f"Parameters: a={customer['a']}, b={customer['b']}, mu={customer['mu']}, log_m={customer['log_m']}, omega_sq={customer['omega_sq']}")