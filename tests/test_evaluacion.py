import numpy as np
import pandas as pd
import pytest

from src import correr


def _tabla(n_jornadas=38, por_jornada=10, semilla=1):
    rng = np.random.default_rng(semilla)
    filas = []
    for j in range(1, n_jornadas + 1):
        efecto = rng.normal(0, 0.02)  # las jornadas comparten un choque: los partidos no son independientes
        for _ in range(por_jornada):
            a = rng.uniform(0.15, 0.25)
            filas.append({"temporada": "2024-25", "jornada": j, "a": a, "b": a + 0.01 + efecto + rng.normal(0, 0.005)})
    return pd.DataFrame(filas)


def test_ic_por_jornada_contiene_la_diferencia_y_es_reproducible():
    t = _tabla()
    lo, hi = correr.ic_por_jornada(t, "b", "a")
    media = (t.b - t.a).mean()
    assert lo < media < hi and lo < 0.01 < hi
    assert correr.ic_por_jornada(t, "b", "a") == [lo, hi]  # semilla fija
    # Remuestrear partidos sueltos ignoraría el choque común y daría un intervalo mucho más estrecho.
    sueltos = t.assign(jornada=np.arange(len(t)))
    lo_s, hi_s = correr.ic_por_jornada(sueltos, "b", "a")
    assert (hi - lo) > 2 * (hi_s - lo_s)


def test_calibracion_de_un_pronostico_perfectamente_calibrado():
    rng = np.random.default_rng(3)
    p = rng.dirichlet([4, 2.5, 3], 20_000)
    r = np.array([rng.choice(3, p=fila) for fila in p])
    t = pd.DataFrame({"p_local": p[:, 0], "p_empate": p[:, 1], "p_visita": p[:, 2], "resultado": r})
    c = correr.calibracion(t, cubos=8)
    assert len(c) == 8 and sum(x["casos"] for x in c) == 3 * len(t)
    assert [x["predicho"] for x in c] == sorted(x["predicho"] for x in c)
    for x in c:
        assert x["observado"] == pytest.approx(x["predicho"], abs=0.02)
