"""Modelo de Poisson para goles: ataque y defensa por equipo, localía y efecto de recién ascendido.

Los partidos recientes pesan más (decaimiento exponencial) y una penalización
ridge encoge hacia el promedio a los equipos con pocos datos.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

MAX_GOLES = 10


class Modelo:
    def __init__(self, vida_media: float, alpha: float):
        self.vida_media, self.alpha = vida_media, alpha

    def _x(self, d: pd.DataFrame) -> np.ndarray:
        n, k = len(d), len(self.equipos)
        idx = {e: i for i, e in enumerate(self.equipos)}
        X = np.zeros((2 * n, 3 + 2 * k))
        for fila, (ataca, defiende, asc_a, asc_d, casa) in enumerate(
                list(zip(d.local, d.visita, d.local_ascendido, d.visita_ascendido, [1] * n))
                + list(zip(d.visita, d.local, d.visita_ascendido, d.local_ascendido, [0] * n))):
            X[fila, 0], X[fila, 1], X[fila, 2] = casa, asc_a, asc_d
            if ataca in idx:
                X[fila, 3 + idx[ataca]] = 1
            if defiende in idx:
                X[fila, 3 + k + idx[defiende]] = 1
        return X

    def ajustar(self, jugados: pd.DataFrame, hasta: pd.Timestamp) -> "Modelo":
        self.equipos = sorted(set(jugados.local) | set(jugados.visita))
        peso = 0.5 ** ((hasta - jugados.fecha).dt.days.to_numpy() / self.vida_media)
        y = np.r_[jugados.gl.to_numpy(float), jugados.gv.to_numpy(float)]
        self.reg = PoissonRegressor(alpha=self.alpha, max_iter=1000, tol=1e-7).fit(self._x(jugados), y, sample_weight=np.r_[peso, peso])
        return self

    def goles_esperados(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = self.reg.predict(self._x(d))
        return mu[: len(d)], mu[len(d):]

    def probabilidades(self, d: pd.DataFrame) -> np.ndarray:
        """Columnas: gana local, empate, gana visita."""
        ml, mv = self.goles_esperados(d)
        g = np.arange(MAX_GOLES + 1)
        pl, pv = poisson.pmf(g[None, :], ml[:, None]), poisson.pmf(g[None, :], mv[:, None])
        m = pl[:, :, None] * pv[:, None, :]
        p = np.stack([np.tril(m, -1).sum((1, 2)), np.trace(m, axis1=1, axis2=2), np.triu(m, 1).sum((1, 2))], axis=1)
        return p / p.sum(1, keepdims=True)


def resultado(d: pd.DataFrame) -> np.ndarray:
    """0 gana local, 1 empate, 2 gana visita."""
    return np.where(d.gl > d.gv, 0, np.where(d.gl == d.gv, 1, 2)).astype(int)


def rps(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Ranked probability score por partido para un resultado ordenado (local, empate, visita)."""
    o = np.eye(3)[r]
    return ((np.cumsum(p, 1) - np.cumsum(o, 1))[:, :2] ** 2).sum(1) / 2


def log_loss(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(r)), r], 1e-12, 1))
