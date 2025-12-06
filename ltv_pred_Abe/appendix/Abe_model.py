# AbeModelクラスの定義
class AbeModel:
    def _calc_G(self, a, b, k, intervals, playtimes):
        '''購買間隔intervalsに対するGの計算''' # 回帰式：a+b*購買間隔 + k*ゲーム時間
        return jnp.exp(-a + b * intervals + k * playtimes ) / (1 + jnp.exp(-a + b * intervals + k * playtimes))

    def _calc_g(self, a, b, k, intervals, playtimes):
        '''購買間隔intervalsに対するgの計算'''
        G = self._calc_G(a, b, k, intervals, playtimes)
        epsilon = 1e-10
        g = b * (1 - G) * G
        return jnp.maximum(g, epsilon)

    def _llh_first_term(self, a, b, k, intervals, playtimes):
        '''尤度の第一項'''
        log_gs = jnp.log(self._calc_g(a, b, k, intervals, playtimes))
        return jnp.sum(log_gs)

    def _llh_second_term(self, mu, T):
        '''尤度の第二項'''
        return - mu * T

    def _integral_term(self, a, b, k, mu, recency, playtime_last): 
        '''第三項の積分計算'''
        x = jnp.linspace(0, recency, 100)
        integrand = (mu * jnp.exp(-mu * x)) / (1 + jnp.exp(-a + b * x + k * playtime_last))
        return jnp.trapezoid(integrand, x)  

    def _llh_third_term(self, a, b, k, mu, intervals, recency, playtimes, playtime_last):
        '''尤度の第三項'''
        value = 1 - self._calc_G(a, b, k, intervals, playtimes) + jnp.exp(mu * recency) * self._integral_term(a, b, k, mu, recency, playtime_last)
        return jnp.log(value)
    
    def _lognormal_term(self, step, hat_log_m, hat_omega_sq, expenditures):
        '''金額モデルの尤度'''
        n = step
        log_expenditures = jnp.log(expenditures)
        return -0.5 * n * jnp.log(2 * jnp.pi * hat_omega_sq) - (1 / (2 * hat_omega_sq)) * jnp.sum((log_expenditures - hat_log_m) ** 2) - jnp.sum(log_expenditures)
        
    def log_likelihood(self, a, b, k, mu, intervals, playtimes, playtime_last, T, recency):
        '''対数尤度の計算'''
        llh_first_term = self._llh_first_term(a, b, k, intervals, playtimes)
        llh_second_term = self._llh_second_term(mu, T)
        llh_third_term = self._llh_third_term(a, b, k, mu, intervals, recency, playtimes, playtime_last)
        return llh_first_term + llh_second_term + llh_third_term