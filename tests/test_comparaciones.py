import numpy as np
import pandas as pd
from scipy.stats import poisson

from src import comparaciones as cmp
from src.modelo import Modelo


def _partidos():
    return pd.DataFrame({"temporada": ["a", "a", "b", "b"], "local": ["A", "B", "A", "C"], "visita": ["B", "C", "C", "B"],
                         "gl": [2, 0, 1, 1], "gv": [0, 0, 1, 3]})


def test_elo_es_de_suma_cero_y_solo_mira_el_pasado():
    d = cmp.elo(_partidos(), h=0)
    assert d.iloc[0] == 0  # A y B parten iguales
    assert d.iloc[1] == -10  # B perdió 10 puntos; C, de la primera temporada, sigue en 1500
    assert d.iloc[2] > 0  # A ganó su único partido antes de enfrentar a C
    p = _partidos().iloc[[0, 2]].assign(temporada=["a", "b"], visita=["B", "D"])
    assert cmp.elo(p, h=0).iloc[1] == 1510 - 1400  # D llega en la segunda temporada, como ascendido


def test_probabilidades_de_elo_suman_uno_y_son_monotonas():
    d = np.linspace(-400, 400, 9)
    p = cmp.probs_elo(d, (0.006, -0.2, 0.8))
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert (np.diff(p[:, 0]) > 0).all() and (np.diff(p[:, 2]) < 0).all()


def test_dixon_coles_con_rho_cero_es_la_poisson():
    ml, mv = np.array([1.6, 0.9]), np.array([1.1, 1.4])
    p = cmp.probs_dc(ml, mv, 0.0)
    g = np.arange(11)
    m = poisson.pmf(g[:, None], ml[0]) * poisson.pmf(g[None, :], mv[0])
    assert np.isclose(p[0, 1], np.trace(m) / m.sum())
    assert np.allclose(p.sum(1), 1)


def test_rho_se_recupera_en_datos_simulados():
    rng = np.random.default_rng(1)
    n, rho = 20000, -0.12
    ml, mv = rng.uniform(1.0, 2.0, n), rng.uniform(0.8, 1.6, n)
    m = cmp.matriz_dc(ml, mv, rho)
    m = (m / m.sum((1, 2), keepdims=True)).reshape(n, -1)
    k = (m.cumsum(1) < rng.random((n, 1))).sum(1)
    gl, gv = k // 11, k % 11
    assert abs(cmp.estimar_rho(ml, mv, gl, gv) - rho) < 0.03
