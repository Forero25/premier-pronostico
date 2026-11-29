"""Rivales del modelo de Poisson, evaluados con el mismo protocolo hacia adelante.

- Elo: un rating por equipo que se actualiza después de cada partido (K = 20, ventaja local de 60 puntos), con las
  probabilidades de local, empate y visita de una regresión logística ordenada ajustada en las temporadas de validación.
- Dixon y Coles (1997): corrige la Poisson independiente en los marcadores bajos (0-0, 1-0, 0-1, 1-1), donde los
  goles de los dos equipos no son independientes. El parámetro ρ se estima en las temporadas de validación.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from src.modelo import MAX_GOLES

# ---------- Elo ----------
def elo(jugados: pd.DataFrame, k=20.0, h=60.0, inicial=1500.0, ascendido=1400.0) -> pd.Series:
    """Diferencia de Elo antes de cada partido (local + ventaja de local − visita), calculada en orden cronológico."""
    r, dif, primera = {}, [], jugados.temporada.iloc[0]
    for t, l, v, gl, gv in zip(jugados.temporada, jugados.local, jugados.visita, jugados.gl, jugados.gv):
        for e in (l, v):
            if e not in r:  # los de la primera temporada parten iguales; los que llegan después, como ascendidos
                r[e] = inicial if t == primera else ascendido
        d = r[l] + h - r[v]
        dif.append(d)
        esperado = 1 / (1 + 10 ** (-d / 400))
        real = 1.0 if gl > gv else 0.5 if gl == gv else 0.0
        r[l] += k * (real - esperado)
        r[v] -= k * (real - esperado)
    return pd.Series(dif, index=jugados.index)


def _probs_ordenadas(d: np.ndarray, b: float, c1: float, c2: float) -> np.ndarray:
    """Logística ordenada: visita | empate | local según la diferencia de Elo."""
    s = lambda x: 1 / (1 + np.exp(-x))
    p_visita = s(c1 - b * d)
    p_hasta_empate = s(c2 - b * d)
    return np.stack([1 - p_hasta_empate, p_hasta_empate - p_visita, p_visita], axis=1)


def ajustar_elo(d: np.ndarray, r: np.ndarray) -> tuple[float, float, float]:
    def nll(x):
        b, c1, g = x
        p = _probs_ordenadas(d, b, c1, c1 + np.exp(g))
        return -np.log(np.clip(p[np.arange(len(r)), r], 1e-12, 1)).sum()
    x = minimize(nll, [0.005, -1.0, 0.0], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-7}).x
    return x[0], x[1], x[1] + np.exp(x[2])


def probs_elo(d: np.ndarray, params) -> np.ndarray:
    return _probs_ordenadas(d, *params)


# ---------- Dixon y Coles ----------
def matriz_dc(ml: np.ndarray, mv: np.ndarray, rho: float) -> np.ndarray:
    g = np.arange(MAX_GOLES + 1)
    m = poisson.pmf(g[None, :], ml[:, None])[:, :, None] * poisson.pmf(g[None, :], mv[:, None])[:, None, :]
    m[:, 0, 0] *= 1 - ml * mv * rho
    m[:, 0, 1] *= 1 + ml * rho
    m[:, 1, 0] *= 1 + mv * rho
    m[:, 1, 1] *= 1 - rho
    return np.clip(m, 0, None)


def probs_dc(ml, mv, rho) -> np.ndarray:
    m = matriz_dc(np.asarray(ml), np.asarray(mv), rho)
    p = np.stack([np.tril(m, -1).sum((1, 2)), np.trace(m, axis1=1, axis2=2), np.triu(m, 1).sum((1, 2))], axis=1)
    return p / p.sum(1, keepdims=True)


def estimar_rho(ml, mv, gl, gv) -> float:
    """Máxima verosimilitud de los marcadores exactos, con las medias de goles del modelo fijas."""
    ml, mv, gl, gv = map(np.asarray, (ml, mv, gl, gv))
    gl, gv = np.minimum(gl, MAX_GOLES).astype(int), np.minimum(gv, MAX_GOLES).astype(int)

    def nll(rho):
        m = matriz_dc(ml, mv, rho)
        m = m / m.sum((1, 2), keepdims=True)
        return -np.log(np.clip(m[np.arange(len(gl)), gl, gv], 1e-12, 1)).sum()
    return float(minimize_scalar(nll, bounds=(-0.3, 0.3), method="bounded").x)
