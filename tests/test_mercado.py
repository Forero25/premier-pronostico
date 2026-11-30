import numpy as np
import pandas as pd
import pytest

from src import mercado


def test_quitar_margen_suma_uno_y_shin_favorece_al_favorito():
    cuotas = np.array([[1.5, 4.2, 7.0], [2.6, 3.3, 2.9]])
    p, s = mercado.proporcional(cuotas), mercado.shin(cuotas)
    assert np.allclose(p.sum(1), 1) and np.allclose(s.sum(1), 1)
    # Shin le quita menos al favorito que el proporcional (sesgo del favorito y el tapado).
    assert s[0, 0] > p[0, 0] and s[0, 2] < p[0, 2]


def test_sin_margen_los_dos_metodos_coinciden():
    q = np.array([[0.5, 0.3, 0.2]])
    assert np.allclose(mercado.shin(1 / q), q, atol=1e-6)
    assert np.allclose(mercado.proporcional(1 / q), q)


def _fixtures():
    of = pd.DataFrame({"fecha": pd.to_datetime(["2022-08-05", "2022-08-05", "2022-08-06"]),
                       "local": ["Arsenal FC", "Manchester City FC", "Fulham FC"], "visita": ["Fulham FC", "Arsenal FC", "Manchester City FC"]})
    fd = pd.DataFrame({"fecha": pd.to_datetime(["2022-08-05", "2022-08-05", "2022-08-06"]),
                       "HomeTeam": ["Arsenal", "Man City", "Fulham"], "AwayTeam": ["Fulham", "Arsenal", "Man City"]})
    return fd, of


def test_empareja_nombres_por_partidos_compartidos():
    fd, of = _fixtures()
    assert mercado.emparejar_nombres(fd, of) == {"Arsenal": "Arsenal FC", "Man City": "Manchester City FC", "Fulham": "Fulham FC"}


def test_codigo_de_temporada():
    assert mercado.codigo("2022-23") == "2223" and mercado.codigo("2025-26") == "2526"
