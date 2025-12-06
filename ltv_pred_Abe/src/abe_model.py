import jax.numpy as jnp


class AbeModel:
    """
    Abe (CY) model core mathematical structure.
    Implemented according to Abe's periodic purchase & dropout model.
    This version returns scalar log-likelihood for MAP estimation.
    """

    def __init__(self, trapz_n: int = 200, eps: float = 1e-12):
        self.trapz_n = trapz_n
        self.eps = eps

    # f(t) = -a + b t + k * playtime
    def _f(self, a, b, k, t, playtime):
        return -a + b * t + k * playtime

    # G(t) = logistic(f(t))
    def _G(self, a, b, k, t, playtime):
        f = self._f(a, b, k, t, playtime)
        return jnp.exp(f) / (1.0 + jnp.exp(f))

    # derivative of f(t) wrt t
    def _df_dt(self, b):
        return b

    # density g(t)
    def _g(self, a, b, k, intervals, playtimes):
        G_vals = self._G(a, b, k, intervals, playtimes)
        df_dt = self._df_dt(b)
        g_vals = df_dt * G_vals * (1.0 - G_vals)
        return jnp.maximum(g_vals, self.eps)

    # First term of likelihood
    def _llh_first_term(self, a, b, k, intervals, playtimes):
        g_vals = self._g(a, b, k, intervals, playtimes)
        return jnp.sum(jnp.log(g_vals))

    # second term
    def _llh_second_term(self, mu, T):
        return -mu * T

    # ∫ mu exp(-mu x) / (1 + exp(-f(x))) dx
    def _integral_term(self, a, b, k, mu, recency, playtime_last):
        x = jnp.linspace(0.0, recency, self.trapz_n)
        denom = 1.0 + jnp.exp(-a + b * x + k * playtime_last)
        integrand = mu * jnp.exp(-mu * x) / denom
        return jnp.trapz(integrand, x)

    # third term
    def _llh_third_term(self, a, b, k, mu, intervals, recency, playtimes, playtime_last):
        G_vals = self._G(a, b, k, intervals, playtimes)
        integral = self._integral_term(a, b, k, mu, recency, playtime_last)
        value = (1.0 - G_vals) + jnp.exp(mu * recency) * integral
        value = jnp.maximum(value, self.eps)
        return jnp.sum(jnp.log(value))

    # total log-likelihood
    def log_likelihood(self, params, intervals, playtimes, playtime_last, T, recency):
        a, b, k, mu = params
        part1 = self._llh_first_term(a, b, k, intervals, playtimes)
        part2 = self._llh_second_term(mu, T)
        part3 = self._llh_third_term(a, b, k, mu, intervals, recency, playtimes, playtime_last)
        return part1 + part2 + part3
