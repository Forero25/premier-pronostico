"""Pruebas sin red de la descarga (src/datos.py y src/wikipedia.py): un servidor falso sustituye a las fuentes."""
import io
import json
import urllib.error

import pytest

from src import datos, wikipedia


def temporada(n=380, quitar=None):
    partidos = [{"date": "2026-08-15", "round": "Matchday 1", "team1": "A FC", "team2": "B FC"} for _ in range(n)]
    if quitar:
        del partidos[0][quitar]
    return json.dumps({"name": "Premier League", "matches": partidos}).encode()


def html_matriz():
    eq = [f"Club {chr(65 + i)}" for i in range(20)]
    cab = "<tr><th>Home \\ Away</th>" + "".join(f"<th>{e}</th>" for e in eq) + "</tr>"
    filas = "".join(f"<tr><th>{a}</th>" + "".join("<td>—</td>" if a == b else "<td></td>" for b in eq) + "</tr>" for a in eq)
    return f"<table>{cab}{filas}</table>"


def test_validar_temporada():
    assert datos.validar_temporada("2026-27", temporada()) == 380
    for malo, motivo in [(b"", "no es el JSON"), (b"<html>404</html>", "no es el JSON"), (b'{"name": "x"}', "no es el JSON"),
                         (temporada(379), "380 partidos"), (temporada(quitar="team2"), "team2"),
                         (temporada()[:5000], "no es el JSON")]:   # descarga cortada a la mitad
        with pytest.raises(ValueError, match=motivo):
            datos.validar_temporada("2026-27", malo)


def test_descargar_guarda_todo_si_todo_esta_bien(tmp_path, monkeypatch):
    monkeypatch.setattr(datos, "RAW", tmp_path)
    monkeypatch.setattr(datos, "WIKI", tmp_path / "wiki.html")
    datos.descargar(pedir=lambda url: temporada(), html_wikipedia=lambda t: html_matriz())
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted([f"{t}.json" for t in datos.TEMPORADAS] + ["wiki.html"])


def test_un_archivo_malo_detiene_la_descarga_sin_dejar_basura(tmp_path, monkeypatch):
    monkeypatch.setattr(datos, "RAW", tmp_path)
    monkeypatch.setattr(datos, "WIKI", tmp_path / "wiki.html")
    previo = tmp_path / f"{datos.TEMPORADAS[0]}.json"
    previo.write_bytes(b"version anterior")
    with pytest.raises(ValueError):
        datos.descargar(pedir=lambda url: temporada(10), html_wikipedia=lambda t: html_matriz())
    assert previo.read_bytes() == b"version anterior" and not list(tmp_path.glob("*.tmp"))
    # una página de Wikipedia sin la matriz tampoco se guarda
    with pytest.raises(ValueError, match="matriz"):
        datos.descargar(pedir=lambda url: temporada(), html_wikipedia=lambda t: "<p>sin tabla</p>")
    assert not (tmp_path / "wiki.html").exists()


def test_wikipedia_con_error_en_la_respuesta():
    error = json.dumps({"error": {"code": "missingtitle", "info": "The page you specified doesn't exist."}}).encode()
    with pytest.raises(ValueError, match="doesn't exist"):
        wikipedia.descargar_html("2026-27", pedir=lambda url: error)
    ok = json.dumps({"parse": {"text": "<table></table>"}}).encode()
    assert wikipedia.descargar_html("2026-27", pedir=lambda url: ok) == "<table></table>"


class Respuesta(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_pedir_reintenta_cortes_y_5xx_pero_no_un_404(monkeypatch):
    monkeypatch.setattr(wikipedia.time, "sleep", lambda s: None)
    fallas = [urllib.error.URLError("corte"), urllib.error.HTTPError("u", 503, "Service Unavailable", {}, None)]
    agentes = []

    def urlopen(req, timeout):
        agentes.append(req.get_header("User-agent"))
        if fallas:
            raise fallas.pop(0)
        return Respuesta(b"ok")

    monkeypatch.setattr(wikipedia.urllib.request, "urlopen", urlopen)
    assert wikipedia.pedir("https://ejemplo") == b"ok"
    assert len(agentes) == 3 and "premier-pronostico" in agentes[0]

    agentes.clear()

    def urlopen_404(req, timeout):
        agentes.append(1)
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    monkeypatch.setattr(wikipedia.urllib.request, "urlopen", urlopen_404)
    with pytest.raises(urllib.error.HTTPError):
        wikipedia.pedir("https://ejemplo")
    assert agentes == [1]


def test_cargar_lee_el_json_en_utf8(tmp_path, monkeypatch):
    """openfootball sirve UTF-8; un nombre con tildes se lee igual sea cual sea la codificación del sistema."""
    monkeypatch.setattr(datos, "RAW", tmp_path)
    monkeypatch.setattr(datos, "TEMPORADAS", ["2025-26", "2026-27"])
    for t in datos.TEMPORADAS:
        partidos = [{"date": "2026-08-15", "round": "Matchday 1", "team1": "Atlético Ñandú", "team2": "B FC", "score": {"ft": [1, 0]}}]
        (tmp_path / f"{t}.json").write_bytes(json.dumps({"matches": partidos}, ensure_ascii=False).encode("utf-8"))
    df = datos.cargar_sin_wikipedia()
    assert df.local.tolist() == ["Atlético Ñandú"] and (df.gl.tolist(), df.gv.tolist()) == ([1], [0])
