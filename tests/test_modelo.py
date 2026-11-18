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


def _html_matriz(equipos, resultados):
    """Matriz de resultados con el formato de Wikipedia (local en filas, visita en columnas)."""
    cab = "<tr><th>Home \\ Away</th>" + "".join(f"<th>{e[:3].upper()}</th>" for e in equipos) + "</tr>"
    filas = ""
    for a in equipos:
        celdas = "".join("<td>—</td>" if a == b else f"<td><a href='#'>{resultados.get((a, b), '')}</a></td>" for b in equipos)
        filas += f"<tr><th><a href='/wiki/{a}' title='{a} F.C.'>{a}</a></th>{celdas}</tr>"
    return f"<p>Updated to match(es) played on 15 November 2026.</p><table><tr><td>otra tabla</td></tr></table><table>{cab}{filas}</table>"


def test_matriz_de_wikipedia_y_emparejamiento():
    from src import wikipedia
    eq = [f"Equipo {chr(65 + i)}" for i in range(20)]
    html = _html_matriz(eq, {(eq[0], eq[1]): "2–1<sup>[a]</sup>", (eq[3], eq[0]): "0–0"})
    partidos = wikipedia.matriz_resultados(html)
    assert {(p["local"], p["visita"], p["gl"], p["gv"]) for p in partidos} == {
        ("Equipo A F.C.", "Equipo B F.C.", 2, 1), ("Equipo D F.C.", "Equipo A F.C.", 0, 0)}
    assert wikipedia.actualizado_hasta(html) == "15 November 2026"
    mapa = wikipedia.emparejar(["Arsenal F.C.", "Brighton & Hove Albion F.C.", "AFC Bournemouth", "Sunderland A.F.C."],
                               ["AFC Bournemouth", "Arsenal FC", "Brighton & Hove Albion FC", "Sunderland AFC"])
    assert mapa == {"Arsenal F.C.": "Arsenal FC", "Brighton & Hove Albion F.C.": "Brighton & Hove Albion FC",
                    "AFC Bournemouth": "AFC Bournemouth", "Sunderland A.F.C.": "Sunderland AFC"}


def test_wikipedia_llena_lo_que_falta_y_detecta_contradicciones(monkeypatch):
    from src import wikipedia
    eq = [f"Club {chr(65 + i)}" for i in range(20)]
    df = pd.DataFrame({"temporada": datos.ACTUAL, "fecha": pd.Timestamp("2026-09-01"), "jornada": 1,
                       "local": [eq[0], eq[2]], "visita": [eq[1], eq[3]], "gl": [2, None], "gv": [1, None],
                       "local_ascendido": False, "visita_ascendido": False})
    df = pd.concat([df, pd.DataFrame({"temporada": datos.ACTUAL, "fecha": pd.Timestamp("2027-05-01"), "jornada": 38,
                                      "local": eq[4:20:2], "visita": eq[5:20:2], "gl": None, "gv": None,
                                      "local_ascendido": False, "visita_ascendido": False})], ignore_index=True)
    html = _html_matriz(eq, {(eq[0], eq[1]): "2–1", (eq[2], eq[3]): "3–3"})
    lleno, control = datos.completar_con_wikipedia(df, html)
    assert (lleno.loc[1, "gl"], lleno.loc[1, "gv"]) == (3, 3)
    assert control["coinciden_con_openfootball"] == 1 and control["completados_desde_wikipedia"] == 1
    import pytest
    with pytest.raises(ValueError, match="no coinciden"):
        datos.completar_con_wikipedia(df, _html_matriz(eq, {(eq[0], eq[1]): "1–1"}))
