"""Resultados y calendario de la Premier League.

- openfootball (dominio público, CC0): calendario de todas las temporadas y marcadores de las pasadas.
- Wikipedia: marcadores de la temporada en curso, porque openfootball dejó de actualizarla
  (ver src/wikipedia.py). Donde las dos fuentes tienen el mismo partido, deben coincidir.
"""
import json
import pathlib

import pandas as pd

from src import wikipedia

BASE = "https://raw.githubusercontent.com/openfootball/football.json/master"
TEMPORADAS = [f"{a}-{str(a + 1)[2:]}" for a in range(2017, 2027)]  # 2017-18 ... 2026-27
RAW = pathlib.Path("data/raw")


ACTUAL = TEMPORADAS[-1]
WIKI = RAW / f"wikipedia_{ACTUAL}.html"


def validar_temporada(temporada: str, contenido: bytes) -> int:
    """Partidos del JSON de openfootball si tiene la forma que lee cargar_sin_wikipedia(); si no, ValueError."""
    try:
        partidos = json.loads(contenido)["matches"]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"openfootball {temporada}: no es el JSON esperado ({e!r})") from e
    # Una temporada completa tiene 380 partidos; menos indica un archivo cortado o a medio subir.
    if not isinstance(partidos, list) or len(partidos) != 380:
        raise ValueError(f"openfootball {temporada}: se esperaban 380 partidos")
    for p in partidos:
        faltan = [c for c in ("date", "round", "team1", "team2") if c not in p]
        if faltan:
            raise ValueError(f"openfootball {temporada}: un partido no trae {faltan}")
    return len(partidos)


def _guardar(destino: pathlib.Path, contenido: bytes) -> None:
    """Escribe en un temporal y renombra: si algo falla, no queda un archivo a medias en data/raw."""
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_bytes(contenido)
    tmp.replace(destino)


def descargar(pedir=wikipedia.pedir, html_wikipedia=wikipedia.descargar_html) -> None:
    """Baja el calendario de cada temporada y la matriz de Wikipedia; revisa cada archivo antes de guardarlo.

    Antes se guardaba lo que llegara y un corte de red tumbaba la corrida semanal sin reintentar; un JSON cortado o
    una página de Wikipedia sin la matriz solo fallaban después, en cargar(), con un error menos claro.
    """
    RAW.mkdir(parents=True, exist_ok=True)
    for t in TEMPORADAS:
        contenido = pedir(f"{BASE}/{t}/en.1.json")
        validar_temporada(t, contenido)
        _guardar(RAW / f"{t}.json", contenido)
    html = html_wikipedia(ACTUAL)
    wikipedia.matriz_resultados(html)  # falla aquí, con su mensaje, si la página no trae la matriz de 20 equipos
    _guardar(WIKI, html.encode("utf-8"))


def completar_con_wikipedia(df: pd.DataFrame, html: str) -> tuple[pd.DataFrame, dict]:
    """Llena los marcadores de la temporada en curso con la matriz de Wikipedia y verifica que,
    donde openfootball ya tenía el resultado, las dos fuentes digan lo mismo."""
    actual = df.temporada == ACTUAL
    propios = sorted(set(df.loc[actual, "local"]) | set(df.loc[actual, "visita"]))
    wiki = wikipedia.matriz_resultados(html)
    mapa = wikipedia.emparejar(sorted({p["local"] for p in wiki} | {p["visita"] for p in wiki}), propios)
    res = {(mapa[p["local"]], mapa[p["visita"]]): (p["gl"], p["gv"]) for p in wiki}
    df = df.copy()
    coinciden, distintos, nuevos = 0, [], 0
    for i in df.index[actual]:
        clave = (df.at[i, "local"], df.at[i, "visita"])
        if clave not in res:
            continue
        gl, gv = res[clave]
        if pd.notna(df.at[i, "gl"]):
            if (int(df.at[i, "gl"]), int(df.at[i, "gv"])) == (gl, gv):
                coinciden += 1
            else:
                distintos.append(f"{clave[0]} {int(df.at[i, 'gl'])}-{int(df.at[i, 'gv'])} {clave[1]} (Wikipedia: {gl}-{gv})")
        else:
            df.at[i, "gl"], df.at[i, "gv"] = gl, gv
            nuevos += 1
    if distintos:
        raise ValueError("openfootball y Wikipedia no coinciden en: " + "; ".join(distintos))
    faltan = set(res) - set(zip(df.loc[actual, "local"], df.loc[actual, "visita"]))
    if faltan:
        raise ValueError(f"Hay resultados de Wikipedia que no están en el calendario: {sorted(faltan)[:5]}")
    return df, {"fuente_resultados": "openfootball (CC0) y Wikipedia (CC BY-SA 4.0) para la temporada en curso",
                "resultados_wikipedia": len(res), "coinciden_con_openfootball": coinciden, "completados_desde_wikipedia": nuevos,
                "wikipedia_actualizada_hasta": wikipedia.actualizado_hasta(html)}


def marcador(p: dict):
    """El marcador final viene como {'ft': [a, b]} o como [a, b], según la temporada."""
    s = p.get("score")
    if isinstance(s, dict):
        s = s.get("ft")
    return tuple(s) if isinstance(s, list) and len(s) == 2 else None


def cargar_sin_wikipedia() -> pd.DataFrame:
    """Una fila por partido; `gl` y `gv` vacíos si aún no se juega. Marca a los recién ascendidos."""
    filas, anteriores = [], None
    for t in TEMPORADAS:
        # Bytes, como en validar_temporada(): json los decodifica en UTF-8 sin depender de la codificación del sistema.
        partidos = json.loads((RAW / f"{t}.json").read_bytes())["matches"]
        equipos = {p["team1"] for p in partidos} | {p["team2"] for p in partidos}
        nuevos = set() if anteriores is None else equipos - anteriores
        for p in partidos:
            m = marcador(p)
            filas.append({"temporada": t, "fecha": p["date"], "jornada": int(p["round"].split()[-1]), "local": p["team1"], "visita": p["team2"],
                          "gl": m[0] if m else None, "gv": m[1] if m else None,
                          "local_ascendido": p["team1"] in nuevos, "visita_ascendido": p["team2"] in nuevos})
        anteriores = equipos
    df = pd.DataFrame(filas)
    df["fecha"] = pd.to_datetime(df.fecha)
    # 2017-18 solo sirve para saber quién ascendió en 2018-19.
    return df[df.temporada != TEMPORADAS[0]].sort_values(["fecha", "local"]).reset_index(drop=True)


def cargar() -> tuple[pd.DataFrame, dict]:
    """Una fila por partido con los marcadores de ambas fuentes, y el control del cruce."""
    df = cargar_sin_wikipedia()
    if not WIKI.exists():
        return df, {"fuente_resultados": "openfootball (CC0)"}
    df, control = completar_con_wikipedia(df, WIKI.read_text(encoding="utf-8"))
    # Partidos que se jugaron antes de su fecha de calendario (aplazados que se adelantaron) no
    # pueden quedar en el futuro: se fechan en el último día con resultados.
    jugados = df.gl.notna() & (df.temporada == ACTUAL)
    hoy = pd.Timestamp.today().normalize()
    df.loc[jugados & (df.fecha > hoy), "fecha"] = hoy
    return df.sort_values(["fecha", "local"]).reset_index(drop=True), control


if __name__ == "__main__":
    descargar()
    d, control = cargar()
    print(control)
    j = d.dropna(subset=["gl"])
    print(f"{len(d)} partidos, {len(j)} jugados, último {j.fecha.max().date()}, pendientes {len(d) - len(j)}")
