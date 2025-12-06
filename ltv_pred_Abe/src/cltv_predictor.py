import jax.numpy as jnp
from .abe_model import AbeModel


class CLTVPredictor:
    """
    Predict purchase probability & CLTV from MAP parameters.
    """

    def __init__(self, abe_model: AbeModel):
        self.model = abe_model

    def purchase_prob(self, params, delta_t, playtime_last):
        a, b, k, mu = params
        G = self.model._G(a, b, k, delta_t, playtime_last)
        return float(G)

    def expected_purchases(self, params, horizon_days=365):
        # approx ∫ g(t) dt over horizon
        a, b, k, mu = params
        t = jnp.linspace(0, horizon_days, 300)
        play = jnp.zeros_like(t)
        g_vals = self.model._g(a, b, k, t, play)
        return float(jnp.trapz(g_vals, t))

    def cyclicity(a, b, d=0.9):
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

    def cltv(self, params, horizon_days, avg_order_value):
        return self.expected_purchases(params, horizon_days) * avg_order_value
