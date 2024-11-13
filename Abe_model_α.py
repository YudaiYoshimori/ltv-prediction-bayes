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


# AbeModelクラスの定義(離脱率に関連する変数の拡充)
class AbeModel:
    def _calc_G(self, a, b, k, m, q, intervals, playtimes, expenditures):
        '''購買間隔intervalsに対するGの計算'''
        return jnp.exp(-a + (b + m * expenditures) * intervals + k * playtimes + q * expenditures) / (1 + jnp.exp(-a + (b + m * expenditures) * intervals + k * playtimes + q * expenditures))

    def _calc_g(self, a, b, k,  m, q, intervals, playtimes, expenditures):
        '''購買間隔intervalsに対するgの計算'''
        G = self._calc_G(a, b, k, m, q, intervals, playtimes, expenditures)
        epsilon = 1e-10
        g = b * (1 - G) * G
        return jnp.maximum(g, epsilon)

    def _llh_first_term(self, a, b, k, m, q, intervals, playtimes, expenditures):
        '''尤度の第一項'''
        log_gs = jnp.log(self._calc_g(a, b, k, m, q, intervals, playtimes, expenditures))
        return jnp.sum(log_gs)

    def _llh_second_term(self, mu, T):
        '''尤度の第二項'''
        return - mu * T

    def _integral_term(self, a, b, k, m, q, mu, recency, playtime_last, last_expenditure): 
        '''第三項の積分計算'''
        x = jnp.linspace(0, recency, 100)
        integrand = (mu * jnp.exp(-mu * x)) / (1 + jnp.exp(-a + (b + m * last_expenditure) * x + k * playtime_last + q * last_expenditure))
        return jnp.trapezoid(integrand, x)  

    def _llh_third_term(self, a, b, k, m, q, mu, intervals, recency, playtimes, playtime_last,expenditures,last_expenditure):
        '''尤度の第三項'''
        value = 1 - self._calc_G(a, b, k, m, q, intervals, playtimes, expenditures) + jnp.exp(mu * recency) * self._integral_term(a, b, k, m, q, mu, recency, playtime_last, last_expenditure)
        return jnp.log(value)
    
    def _lognormal_term(self, step, hat_log_m, hat_omega_sq, expenditures):
        '''金額モデルの尤度'''
        n = step
        return -0.5 * n * jnp.log(2 * jnp.pi * hat_omega_sq) - (1 / (2 * hat_omega_sq)) * jnp.sum((expenditures - hat_log_m)**2)

    def log_likelihood(self, a, b, k, mu, m, q, intervals, playtimes, playtime_last, T, recency, step, expenditures, hat_log_m, hat_omega_sq, last_expenditure):
        '''対数尤度の計算'''
        llh_first_term = self._llh_first_term(a, b, k, m, q, intervals, playtimes, expenditures)
        llh_second_term = self._llh_second_term(mu, T)
        llh_third_term = self._llh_third_term(a, b, k, m, q, mu, intervals, recency, playtimes, playtime_last,expenditures, last_expenditure)
        lognormal_term = self._lognormal_term(step, hat_log_m, hat_omega_sq, expenditures)
        return llh_first_term + llh_second_term + llh_third_term + lognormal_term
    

# AbeModelクラスの定義(金額モデルの拡充)
class AbeModel:
    def _calc_G(self, a, b, k, m, q, intervals, playtimes, expenditures):
        '''購買間隔intervalsに対するGの計算'''
        return jnp.exp(-a + (b + m * expenditures) * intervals + k * playtimes + q * expenditures) / (1 + jnp.exp(-a + (b + m * expenditures) * intervals + k * playtimes + q * expenditures))

    def _calc_g(self, a, b, k, m, q, intervals, playtimes, expenditures):
        '''購買間隔intervalsに対するgの計算'''
        G = self._calc_G(a, b, k, m, q, intervals, playtimes, expenditures)
        epsilon = 1e-10
        g = b * (1 - G) * G
        return jnp.maximum(g, epsilon)

    def _llh_first_term(self, a, b, k, m, q, intervals, playtimes, expenditures):
        '''尤度の第一項'''
        log_gs = jnp.log(self._calc_g(a, b, k, m, q, intervals, playtimes, expenditures))
        return jnp.sum(log_gs)

    def _llh_second_term(self, mu, T):
        '''尤度の第二項'''
        return - mu * T

    def _integral_term(self, a, b, k, m, q, mu, recency, playtime_last, last_expenditure): 
        '''第三項の積分計算'''
        x = jnp.linspace(0, recency, 100)
        integrand = (mu * jnp.exp(-mu * x)) / (1 + jnp.exp(-a + (b + m * last_expenditure) * x + k * playtime_last + q * last_expenditure))
        return jnp.trapezoid(integrand, x)  

    def _llh_third_term(self, a, b, k, m, q, mu, intervals, recency, playtimes, playtime_last, expenditures, last_expenditure):
        '''尤度の第三項'''
        value = 1 - self._calc_G(a, b, k, m, q, intervals, playtimes, expenditures) + jnp.exp(mu * recency) * self._integral_term(a, b, k, m, q, mu, recency, playtime_last, last_expenditure)
        return jnp.log(value)
    
    def _lognormal_mixture_term(self, expenditures, log_m_k, omega_sq_k, pi_k):
        '''金額モデルの対数混合正規分布の尤度'''
        log_likelihood_terms = []
        log_expenditures = jnp.log(expenditures)  # expendituresの対数を計算
        n = 5  # データ数

        # 各カテゴリの対数正規分布の尤度を計算
        for log_m, omega_sq, pi in zip(log_m_k, omega_sq_k, pi_k):
        # 一般的な正規分布の対数尤度に基づいた修正版
            log_pdf_k = -0.5 * n * jnp.log(2 * jnp.pi * omega_sq) - (1 / (2 * omega_sq)) * jnp.sum((log_expenditures - log_m) ** 2)
            weighted_log_pdf_k = jnp.log(pi) + log_pdf_k  # 混合比率を掛け合わせた対数尤度
            log_likelihood_terms.append(weighted_log_pdf_k)
    
        # 各カテゴリの対数尤度を合計して最終的な尤度を得る
        log_likelihood_terms = jnp.vstack(log_likelihood_terms)
        log_mixture_likelihood = jax.scipy.special.logsumexp(log_likelihood_terms, axis=0)
    
        return jnp.sum(log_mixture_likelihood)
 
    def log_likelihood(self, a, b, k, mu, m, q, intervals, playtimes, playtime_last, T, recency, expenditures, log_m_k, omega_sq_k, pi_k, last_expenditure):
        '''対数尤度の計算'''
        llh_first_term = self._llh_first_term(a, b, k, m, q, intervals, playtimes, expenditures)
        llh_second_term = self._llh_second_term(mu, T)
        llh_third_term = self._llh_third_term(a, b, k, m, q, mu, intervals, recency, playtimes, playtime_last, expenditures, last_expenditure)
        # 対数混合正規分布を使用した金額モデルの尤度
        lognormal_mixture_term = self._lognormal_mixture_term(expenditures, log_m_k, omega_sq_k, pi_k)
        
        return llh_first_term + llh_second_term + llh_third_term + lognormal_mixture_term