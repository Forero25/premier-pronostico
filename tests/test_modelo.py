import numpy as np
import pandas as pd

from src import datos, modelo


def test_marcador_en_sus_dos_formatos():
    assert datos.marcador({"score": {"ht": [1, 0], "ft": [3, 0]}}) == (3, 0)
    assert datos.marcador({"score": [0, 0]}) == (0, 0)
    assert datos.marcador({"score": None}) is None and datos.marcador({}) is None


def test_rps_y_log_loss():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1 / 3, 1 / 3, 1 / 3]])
    r = np.array([0, 0, 1])
    assert np.allclose(modelo.rps(p, r), [0.0, 1.0, 1 / 9])   # acierto total, error total, uniforme con empate
    assert np.isclose(modelo.log_loss(p, r)[2], np.log(3))


def _liga(n=240, semilla=1):
    rng = np.random.default_rng(semilla)
    eq = [f"E{i}" for i in range(6)]
    filas = []
    for k in range(n):
        a, b = rng.choice(6, 2, replace=False)
        filas.append({"fecha": pd.Timestamp("2024-01-01") + pd.Timedelta(days=k), "local": eq[a], "visita": eq[b],
                      "gl": rng.poisson(2.4 if a == 0 else 1.2), "gv": rng.poisson(0.5 if a == 0 else 1.0),
                      "local_ascendido": False, "visita_ascendido": False})
    return pd.DataFrame(filas)


def test_el_modelo_recupera_al_equipo_fuerte_y_da_probabilidades_validas():
    d = _liga()
    m = modelo.Modelo(vida_media=365, alpha=0.001).ajustar(d, d.fecha.max())
    cruce = pd.DataFrame({"local": ["E0", "E3"], "visita": ["E3", "E4"], "local_ascendido": False, "visita_ascendido": False})
    p = m.probabilidades(cruce)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert p[0, 0] > p[1, 0] and p[0, 0] > 0.6          # E0 de local es claro favorito
    desconocido = pd.DataFrame({"local": ["NUEVO"], "visita": ["E3"], "local_ascendido": [True], "visita_ascendido": [False]})
    assert np.allclose(m.probabilidades(desconocido).sum(1), 1)   # un equipo sin historia no rompe nada
