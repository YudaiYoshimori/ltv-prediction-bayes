# AbeModelクラスの定義
class AbeModel:
    def _calc_G(self, a, b, k, intervals, playtimes):
        '''購買間隔intervalsに対するGの計算'''
        return jnp.exp(-a + b * intervals + k * playtimes) / (1 + jnp.exp(-a + b * intervals + k * playtimes))

    def _calc_g(self, a, b, k, intervals, playtimes):
        '''購買間隔intervalsに対するgの計算'''
        G = self._calc_G(a, b, k, intervals, playtimes)
        epsilon = 1e-10
        g = b * (1 - G) * G
        return jnp.maximum(g, epsilon)

    def _llh_first_term(self, a, b, k, intervals, playtimes):
        '''尤度の第一項'''
        log_gs = jnp.log(self._calc_g(a, b, k,  intervals, playtimes))
        return jnp.sum(log_gs)

    def _llh_second_term(self, mu, T):
        '''尤度の第二項'''
        return - mu * T

    def _integral_term(self, a, b, k, mu, recency, playtime_last): 
        '''第三項の積分計算'''
        x = jnp.linspace(0, recency, 100)
        #expend_last = expenditures[-1] # (追加)最終購買時点の購入金額⇒ない方がrhatが収束している⇒購買金額と離脱はあんまり関係なし？？
        integrand = (mu * jnp.exp(-mu * x)) / (1 + jnp.exp(-a + b * x + k * playtime_last))
        return jnp.trapezoid(integrand, x)  

    def _llh_third_term(self, a, b, k, mu, recency, playtimes, playtime_last,):
        '''尤度の第三項'''
        value = 1 - self._calc_G(a, b, k, recency, playtimes) + jnp.exp(mu * recency) * self._integral_term(a, b, k, mu, recency, playtime_last)
        return jnp.log(value)

    def log_likelihood(self, a, b, k, mu, intervals, playtimes, playtime_last, T, recency):
        '''対数尤度の計算'''
        llh_first_term = self._llh_first_term(a, b, k, intervals, playtimes)
        llh_second_term = self._llh_second_term(mu, T)
        llh_third_term = self._llh_third_term(a, b, k, mu, recency, playtimes, playtime_last)
        return llh_first_term + llh_second_term + llh_third_term

# NumPyroモデルの定義
def numpyro_model(intervals, playtimes, playtime_last, T, recency, log_m, omega_sq):
    a = numpyro.sample("a", dist.Normal(0, 1))
    b = numpyro.sample("b", dist.Normal(0, 1))
    k = numpyro.sample("k", dist.Normal(0, 1))
    mu = numpyro.sample("mu", dist.Gamma(2.0, 2.0))
    log_m = numpyro.sample("log_m", dist.Normal(log_m, jnp.sqrt(omega_sq)))
    omega_sq = numpyro.sample("omega_sq", dist.InverseGamma(3.0, 3.0))

    abe_model = AbeModel()
    log_likelihood = abe_model.log_likelihood(a, b, k, mu, intervals, playtimes, playtime_last, T, recency)
    numpyro.factor("log_likelihood", log_likelihood)

# MCMC実行関数
def run_mcmc(intervals, playtimes, playtime_last, T, recency, log_m, omega_sq, num_samples=4000, num_warmup=2000):
    kernel = NUTS(numpyro_model)
    mcmc = MCMC(kernel, num_samples=num_samples, num_warmup=num_warmup)
    mcmc.run(jax.random.PRNGKey(0), intervals=intervals, playtimes=playtimes, playtime_last=playtime_last, T=T, recency=recency, log_m=log_m, omega_sq=omega_sq)
    return mcmc