# NumPyroモデルの定義
def numpyro_model(intervals, playtimes, playtime_last, T, recency, expenditures, last_expenditure, step, num_categories=1):
    # 超事前分布
    #code_mean_a = numpyro.sample("area_mean_a", dist.Normal(0, 1))
    #code_std_a = numpyro.sample("area_std_a", dist.HalfNormal(1))
    #code_mean_b = numpyro.sample("area_mean_b", dist.Normal(0, 1))
    #code_std_b = numpyro.sample("area_std_b", dist.HalfNormal(1))
    #code_mean_k = numpyro.sample("area_mean_k", dist.Normal(0, 1))
    #code_std_k = numpyro.sample("area_std_k", dist.HalfNormal(1))
    #code_mean_m = numpyro.sample("area_mean_m", dist.Normal(0, 1))
    #code_std_m = numpyro.sample("area_std_m", dist.HalfNormal(1))
    #code_mean_q = numpyro.sample("area_mean_q", dist.Normal(0, 1))
    #code_std_q = numpyro.sample("area_std_q", dist.HalfNormal(1))
    #code_g_1 = numpyro.sample("area_g_1", dist.Gamma(2.0, 2.0))
    #code_g_2 = numpyro.sample("area_g_2", dist.Gamma(2.0, 2.0))

    # 事前分布
    pi = numpyro.sample("pi", dist.Dirichlet(jnp.ones(num_categories)))  # 混合比率 (ディリクレ分布)
    log_m_k = numpyro.sample("log_m_k", dist.HalfNormal(1).expand([num_categories]))  # 各カテゴリの平均 (半正規分布)
    omega_sq_k = numpyro.sample("omega_sq_k", dist.InverseGamma(3.0, 3.0).expand([num_categories]))  # 各カテゴリの分散 (逆ガンマ分布)

    a = numpyro.sample("a", dist.Normal(0, 1))
    b = numpyro.sample("b", dist.Normal(0, 1))
    k = numpyro.sample("k", dist.Normal(0, 1))
    mu = numpyro.sample("mu", dist.Gamma(3, 3))
    m = numpyro.sample("m", dist.Normal(0, 1))
    q = numpyro.sample("q", dist.Normal(0, 1))
  
    # AbeModelのインスタンスを作成し、対数尤度を計算
    abe_model = AbeModel()
    log_likelihood = abe_model.log_likelihood(
        a, b, k, mu, m, q, intervals, playtimes, playtime_last, T, recency, expenditures, step,
        log_m_k, omega_sq_k, pi, last_expenditure
    )
    
    numpyro.factor("log_likelihood", log_likelihood)

# MCMC実行関数
def run_mcmc(intervals, 
             playtimes, 
             playtime_last, 
             T, 
             recency, 
             expenditures, 
             last_expenditure,
             step,
             num_samples=4000, 
             num_warmup=2000, 
             num_categories=1):
    kernel = NUTS(numpyro_model)
    mcmc = MCMC(kernel, num_samples=num_samples, num_warmup=num_warmup)
    mcmc.run(
        jax.random.PRNGKey(0), 
        intervals=intervals, 
        playtimes=playtimes, 
        playtime_last=playtime_last, 
        T=T, 
        recency=recency, 
        expenditures=expenditures,
        last_expenditure=last_expenditure,
        step=step,
        num_categories=num_categories
    )
    return mcmc

# 推定パラメータを保存する辞書
parameter_estimates = {}

# 各customer_idについてパラメータ推定を行うループ
for customer_id, customer_data in df_test.groupby('customer_id'):
    print(f"Processing customer_id: {customer_id}")
    
    # 顧客の購買履歴情報を準備
    intervals = jnp.array([int(x) for x in customer_data['intervals'].iloc[0]])  # 購買間隔を整数のJAX配列に変換
    playtimes = jnp.array([int(x) for x in customer_data['playtimes'].iloc[0]])  # 各購買時点のゲームプレイ時間を整数のJAX配列に変換
    playtime_last = jnp.float32(customer_data['playtime_last'].iloc[0])  # 最後のゲームプレイ時間をfloat32に変換
    T = jnp.float32(customer_data['T'].iloc[0])  # 観測期間をfloat32に変換
    recency = jnp.float32(customer_data['recency'].iloc[0])  # 最後の購買から観測終了までの期間をfloat32に変換
    expenditures = jnp.array([float(x) for x in customer_data['expenditures'].iloc[0]])  # 購買ごとの支払金額をfloatのJAX配列に変換
    last_expenditure = jnp.float32(customer_data['last_expenditure'].iloc[0])  # 最終購買時点の売上をfloat32に変換
    step = jnp.int32(customer_data['step'].iloc[0])  # 購買ステップ数をint32に変換

    try:
        # MCMCによるパラメータ推定
        mcmc = run_mcmc(
            intervals,         # ロジスティック回帰モデルのt部分
            playtimes,         # ロジスティック回帰モデルの追加変数部分
            playtime_last,     # recency期間中のゲームプレイ時間
            expenditures,      # 購買時に発生した売上
            last_expenditure,  # 最終購買時点の売上
            T,                 # 初回購買から打ち切りまでの期間
            recency,           # 最終購買から打ち切りまでの期間
            step               # 購買ステップ数
        )
        
        # サンプルから要約統計を計算して保存
        samples = mcmc.get_samples()
        parameter_summary = {param: samples[param].mean() for param in samples.keys()}
        
        # 推定結果の保存
        parameter_estimates[customer_id] = parameter_summary
        print(f"Parameters for customer_id {customer_id} saved.")
    
    except Exception as e:
        print(f"Error processing customer_id {customer_id}: {e}")
