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


# ---------- Cruce con las cuotas: archivos sintéticos con la forma de football-data (nunca los reales) ----------

def _csv(carpeta, temporada, filas):
    """filas: (fecha dd/mm/aaaa, local, visita, goles local, goles visita, cuotas promedio de cierre)."""
    texto = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,AvgCH,AvgCD,AvgCA\n" + "".join(
        f"E0,{f},{l},{v},{gl},{gv},{a},{b},{c}\n" for f, l, v, gl, gv, (a, b, c) in filas) + ",,,,,,,,\n"
    (carpeta / f"E0_{mercado.codigo(temporada)}.csv").write_bytes(texto.encode("latin-1"))


# Cuatro equipos, todos contra todos en tres fechas: los nombres se emparejan por los votos de los días compartidos.
OF = {"ARS": "Arsenal FC", "CRY": "Crystal Palace FC", "FUL": "Fulham FC", "MUN": "Manchester United FC"}
FD = {"ARS": "Arsenal", "CRY": "Crystal Palace", "FUL": "Fulham", "MUN": "Man United"}
PARTIDOS = [("2022-08-05", "ARS", "CRY", 2, 0, (1.8, 3.8, 4.5)), ("2022-08-05", "FUL", "MUN", 2, 2, (3.4, 3.5, 2.2)),
            ("2022-08-13", "ARS", "FUL", 4, 2, (1.4, 5.0, 8.0)), ("2022-08-13", "CRY", "MUN", 1, 2, (3.3, 3.4, 2.3)),
            ("2022-08-20", "MUN", "ARS", 3, 1, (3.6, 3.7, 2.0)), ("2022-08-20", "CRY", "FUL", 1, 1, (2.2, 3.3, 3.5))]


def _pred(temporada="2022-23"):
    return pd.DataFrame({"temporada": temporada, "fecha": pd.to_datetime([f for f, *_ in PARTIDOS]),
                         "local": [OF[l] for _, l, *_ in PARTIDOS], "visita": [OF[v] for _, _, v, *_ in PARTIDOS],
                         "gl": [g for *_, g, _, _ in PARTIDOS], "gv": [g for *_, g, _ in PARTIDOS], "jornada": [1, 1, 2, 2, 3, 3]})


def _filas(partidos=PARTIDOS):
    return [(pd.Timestamp(f).strftime("%d/%m/%Y"), FD[l], FD[v], gl, gv, c) for f, l, v, gl, gv, c in partidos]


@pytest.fixture
def cuotas(tmp_path, monkeypatch):
    monkeypatch.setattr(mercado, "CUOTAS", tmp_path)
    return tmp_path


def test_leer_fechas_dia_primero_y_quita_filas_vacias(cuotas):
    _csv(cuotas, "2022-23", _filas())
    d = mercado.leer("2022-23")
    assert len(d) == 6 and d.fecha.iloc[2] == pd.Timestamp("2022-08-13")  # 13/08, no 08/13
    assert (d.temporada == "2022-23").all()


def test_cruzar_une_cuotas_y_verifica_marcadores(cuotas):
    _csv(cuotas, "2022-23", _filas()[::-1])  # el orden del archivo no importa
    m = mercado.cruzar(_pred(), ["2022-23"])
    assert len(m) == 6
    fila = m[(m.local == "Arsenal FC") & (m.visita == "Fulham FC")]
    assert fila[["AvgCH", "AvgCD", "AvgCA"]].to_numpy().tolist() == [[1.4, 5.0, 8.0]]


def test_cruzar_falla_si_el_marcador_no_coincide(cuotas):
    filas = _filas()
    filas[3] = filas[3][:3] + (2, 2) + filas[3][5:]
    _csv(cuotas, "2022-23", filas)
    with pytest.raises(ValueError, match="marcadores"):
        mercado.cruzar(_pred(), ["2022-23"])


def test_cruzar_falla_si_un_partido_no_tiene_cuotas(cuotas):
    _csv(cuotas, "2022-23", _filas()[:5])
    with pytest.raises(ValueError, match="sin cuotas"):
        mercado.cruzar(_pred(), ["2022-23"])


def test_ic_jornada_remuestrea_jornadas_completas():
    d = pd.DataFrame({"temporada": "2022-23", "jornada": np.repeat(np.arange(1, 21), 10)})
    assert mercado.ic_jornada(d, np.full(200, 0.03)) == [0.03, 0.03]
    # Diferencias que solo cambian entre jornadas: el intervalo contiene la media y tiene ancho.
    x = np.repeat(np.linspace(-0.05, 0.05, 20), 10)
    lo, hi = mercado.ic_jornada(d, x)
    assert lo < 0 < hi and hi - lo > 0.01


def test_calibracion_cubre_todas_las_probabilidades():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([2, 1.5, 1.5], 400)
    r = np.array([rng.choice(3, p=f) for f in p])
    c = mercado.calibracion(p, r)
    assert sum(x["casos"] for x in c) == 1200 and len(c) == 8
    assert all(abs(x["predicho"] - x["observado"]) < 0.15 for x in c)  # probabilidades bien calibradas por construcción


def _temporada_completa(n=380, columnas="Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,AvgCH,AvgCD,AvgCA"):
    filas = "".join(f"E0,01/09/2022,Local {i},Visita {i},1,0,2.0,3.4,3.9\n" for i in range(n))
    return (columnas + "\n" + filas + ",,,,,,,,\n").encode("latin-1")


@pytest.fixture
def sin_pausa(monkeypatch):
    monkeypatch.setattr(mercado.time, "sleep", lambda s: None)


def test_descargar_guarda_una_temporada_valida(cuotas, sin_pausa):
    pedidas = []
    mercado.descargar(["2022-23"], pedir=lambda url: pedidas.append(url) or _temporada_completa())
    assert pedidas == ["https://www.football-data.co.uk/mmz4281/2223/E0.csv"]
    assert (cuotas / "E0_2223.csv").read_bytes() == _temporada_completa()
    assert not list(cuotas.glob("*.parcial"))


def test_descargar_no_vuelve_a_pedir_una_temporada_guardada(cuotas, sin_pausa):
    (cuotas / "E0_2223.csv").write_bytes(_temporada_completa())
    mercado.descargar(["2022-23"], pedir=lambda url: pytest.fail("no debía pedir"))


@pytest.mark.parametrize("contenido, motivo", [
    (b"<html><body>Service Unavailable</body></html>", "columnas"),
    (_temporada_completa(columnas="Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A"), "AvgCH"),
    (_temporada_completa(n=200), "200 partidos"),
    (b"", "CSV"),
])
def test_descargar_no_guarda_un_archivo_que_no_sirve(cuotas, sin_pausa, contenido, motivo):
    with pytest.raises(SystemExit, match=motivo):
        mercado.descargar(["2022-23"], pedir=lambda url: contenido)
    assert not list(cuotas.iterdir())  # nada queda en la caché: la próxima corrida lo vuelve a pedir
