# NumPyroモデルの定義
def numpyro_model(intervals, playtimes, playtime_last, T, recency):
    a = numpyro.sample("a", dist.Normal(0, 10))
    b = numpyro.sample("b", dist.Normal(0, 10))
    k = numpyro.sample("k", dist.Normal(0, 10))
    mu = numpyro.sample("mu", dist.Gamma(3, 3))

    abe_model = AbeModel()
    log_likelihood = abe_model.log_likelihood(a, b, k, mu, intervals, playtimes, playtime_last, T, recency)
    numpyro.factor("log_likelihood", log_likelihood)

# MCMC実行関数
def run_mcmc(intervals, 
             playtimes, 
             playtime_last, 
             T, 
             recency, 
             # expenditures, 
             # step,
             num_samples=5000, num_warmup=3000):
    kernel = NUTS(numpyro_model)
    mcmc = MCMC(kernel, num_samples=num_samples, num_warmup=num_warmup)
    mcmc.run(jax.random.PRNGKey(0), 
             intervals=intervals, 
             playtimes=playtimes, 
             playtime_last=playtime_last, 
             T=T, 
             recency=recency, 
             )
    return mcmc