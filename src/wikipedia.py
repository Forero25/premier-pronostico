"""Resultados de la temporada en curso desde la matriz de resultados de Wikipedia.

openfootball, la fuente del calendario y de las temporadas pasadas, dejó de subir marcadores de
2026-27 después del 20 de septiembre. Wikipedia mantiene al día la matriz de resultados de cada
temporada (local en filas, visitante en columnas). De ahí salen los marcadores; las fechas siguen
viniendo del calendario de openfootball, porque la matriz no las trae. Los marcadores son hechos;
el texto de Wikipedia está bajo CC BY-SA 4.0.
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.parse
import urllib.request
from html.parser import HTMLParser

API = "https://en.wikipedia.org/w/api.php"
AGENTE = "premier-pronostico/1.0 (https://github.com/Forero25/premier-pronostico)"
MARCADOR = re.compile(r"^\s*(\d+)\s*[–\-−]\s*(\d+)")
ACTUALIZADO = re.compile(r"Updated to match(?:\(es\)|es)? played on (\d{1,2} \w+ \d{4})")


def pagina(temporada: str) -> str:
    """«2026-27» -> «2026–27 Premier League»."""
    a, b = temporada.split("-")
    return f"{a}–{b} Premier League"


def descargar_html(temporada: str) -> str:
    q = urllib.parse.urlencode({"action": "parse", "page": pagina(temporada), "prop": "text", "format": "json",
                                "formatversion": 2, "redirects": 1})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": AGENTE})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["parse"]["text"]


class _Tablas(HTMLParser):
    """Extrae cada tabla como lista de filas; cada celda es (texto, es_encabezado, title del primer enlace)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tablas, self._pila, self._celda = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._pila.append([])
        elif tag == "tr" and self._pila:
            self._pila[-1].append([])
        elif tag in ("td", "th") and self._pila and self._pila[-1]:
            self._celda = {"texto": "", "th": tag == "th", "title": None}
        elif tag == "a" and self._celda is not None and self._celda["title"] is None:
            self._celda["title"] = dict(attrs).get("title")
        elif tag in ("sup", "style") and self._celda is not None:
            self._celda["_ignorar"] = self._celda.get("_ignorar", 0) + 1

    def handle_endtag(self, tag):
        if tag in ("sup", "style") and self._celda is not None and self._celda.get("_ignorar"):
            self._celda["_ignorar"] -= 1
        elif tag in ("td", "th") and self._celda is not None and self._pila and self._pila[-1]:
            self._pila[-1][-1].append((self._celda["texto"].strip(), self._celda["th"], self._celda["title"]))
            self._celda = None
        elif tag == "table" and self._pila:
            self.tablas.append(self._pila.pop())

    def handle_data(self, data):
        if self._celda is not None and not self._celda.get("_ignorar"):
            self._celda["texto"] += data


def matriz_resultados(html: str) -> list[dict]:
    """Partidos jugados según la matriz de resultados: [{local, visita, gl, gv}] con nombres de Wikipedia."""
    p = _Tablas()
    p.feed(html)
    for t in p.tablas:
        filas = [f for f in t if f]
        if len(filas) < 21:
            continue
        cuerpo = [f for f in filas[1:] if len(f) == 21 and f[0][1]]   # fila con encabezado (equipo) + 20 celdas
        if len(cuerpo) != 20 or "home" not in filas[0][0][0].lower():
            continue
        equipos = [f[0][2] or f[0][0] for f in cuerpo]
        partidos = []
        for i, f in enumerate(cuerpo):
            for j, (texto, _, _) in enumerate(f[1:]):
                m = MARCADOR.match(texto)
                if i != j and m:
                    partidos.append({"local": equipos[i], "visita": equipos[j], "gl": int(m.group(1)), "gv": int(m.group(2))})
        return partidos
    raise ValueError("No encontré la matriz de resultados (20 equipos) en la página de Wikipedia.")


def actualizado_hasta(html: str) -> str | None:
    texto = re.sub(r"<[^>]+>", " ", html)
    fechas = ACTUALIZADO.findall(re.sub(r"\s+", " ", texto))
    return fechas[0] if fechas else None


def _tokens(nombre: str) -> frozenset[str]:
    s = unicodedata.normalize("NFKD", nombre).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)  # «Arsenal F.C.» o «Sunderland (football club)»
    s = re.sub(r"[^a-z ]", " ", s.replace("a.f.c.", " ").replace("f.c.", " "))
    return frozenset(w for w in s.split() if w not in {"fc", "afc", "and", "the"})


def emparejar(wiki: list[str], propios: list[str]) -> dict[str, str]:
    """Nombre de Wikipedia -> nombre de openfootball. Falla si algún equipo queda sin pareja o con dos."""
    tp = {n: _tokens(n) for n in propios}
    mapa = {}
    for w in wiki:
        tw = _tokens(w)
        exactos = [n for n, t in tp.items() if t == tw]
        candidatos = exactos or [n for n, t in tp.items() if t <= tw or tw <= t]
        if len(candidatos) != 1:
            raise ValueError(f"No pude emparejar «{w}» con un equipo del calendario: {candidatos}")
        mapa[w] = candidatos[0]
    if len(set(mapa.values())) != len(mapa):
        raise ValueError("Dos equipos de Wikipedia quedaron emparejados con el mismo equipo del calendario.")
    return mapa
