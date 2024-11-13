# NumPyroモデルの定義
def numpyro_model(intervals, playtimes, playtime_last, T, recency, expenditures, last_expenditure, num_categories=2):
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
    log_m_k = numpyro.sample("log_m_k", dist.HalfNormal(5).expand([num_categories]))  # 各カテゴリの平均 (半正規分布)
    omega_sq_k = numpyro.sample("omega_sq_k", dist.InverseGamma(3.0, 3.0).expand([num_categories]))  # 各カテゴリの分散 (逆ガンマ分布)

    a = numpyro.sample("a", dist.Normal(0, 5))
    b = numpyro.sample("b", dist.Normal(0, 5))
    k = numpyro.sample("k", dist.Normal(0, 5))
    mu = numpyro.sample("mu", dist.Gamma(3, 3))
    m = numpyro.sample("m", dist.Normal(0, 5))
    q = numpyro.sample("q", dist.Normal(0, 5))
  
    # AbeModelのインスタンスを作成し、対数尤度を計算
    abe_model = AbeModel()
    log_likelihood = abe_model.log_likelihood(
        a, b, k, mu, m, q, intervals, playtimes, playtime_last, T, recency, expenditures, 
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
             num_samples=4000, 
             num_warmup=2000, 
             num_categories=2):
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
        num_categories=num_categories
    )
    return mcmc