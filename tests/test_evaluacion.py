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


def _liga_con_jornadas(n_fechas=60, semilla=2):
    rng = np.random.default_rng(semilla)
    eq = [f"E{i}" for i in range(6)]
    filas = []
    for k in range(n_fechas):
        orden = rng.permutation(6)
        for a, b in zip(orden[::2], orden[1::2]):
            filas.append({"temporada": "2023-24" if k < 40 else "2024-25", "jornada": k % 40 + 1,
                          "fecha": pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * k), "local": eq[a], "visita": eq[b],
                          "gl": float(rng.poisson(2.2 if a == 0 else 1.3)), "gv": float(rng.poisson(1.0)),
                          "local_ascendido": False, "visita_ascendido": False})
    return pd.DataFrame(filas)


def test_hacia_adelante_no_mira_el_futuro():
    d = _liga_con_jornadas()
    base = correr.hacia_adelante(d, ["2024-25"], vida=365, alpha=0.002)
    assert len(base) == 20 * 3 and set(base.temporada) == {"2024-25"}
    assert np.allclose(base[["p_local", "p_empate", "p_visita"]].sum(axis=1), 1)
    # Cambiar los resultados de la última fecha no puede mover ningún pronóstico anterior ni el de esa misma fecha.
    ultima = d.fecha.max()
    alterada = d.copy()
    alterada.loc[alterada.fecha == ultima, ["gl", "gv"]] = [9.0, 0.0]
    otra = correr.hacia_adelante(alterada, ["2024-25"], vida=365, alpha=0.002)
    cols = ["p_local", "p_empate", "p_visita", "ml", "mv"]
    pd.testing.assert_frame_equal(base[cols], otra[cols])
    assert (otra.loc[otra.fecha == ultima, "rps"] != base.loc[base.fecha == ultima, "rps"]).any()


def test_en_borde_distingue_el_interior_de_la_rejilla():
    rejilla = [(v, a) for v in (1, 2, 3) for a in (10, 20, 30)]
    assert not correr.en_borde(rejilla, 2, 20)
    assert correr.en_borde(rejilla, 3, 20) and correr.en_borde(rejilla, 2, 10) and correr.en_borde(rejilla, 1, 30)


def test_la_eleccion_publicada_esta_en_la_rejilla():
    """La elección publicada sale de la rejilla vigente. Si alguna vez queda en el borde, `elegido.en_borde` lo dice
    en lugar de detener el pronóstico semanal."""
    import json, pathlib
    elegido = json.loads(pathlib.Path("publicado/evaluacion.json").read_text(encoding="utf-8"))["elegido"]
    assert (elegido["vida_media"], elegido["alpha"]) in correr.REJILLA
