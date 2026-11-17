"""Resultados y calendario de la Premier League desde openfootball (dominio público, CC0)."""
import json
import pathlib
import urllib.request

import pandas as pd

BASE = "https://raw.githubusercontent.com/openfootball/football.json/master"
TEMPORADAS = [f"{a}-{str(a + 1)[2:]}" for a in range(2017, 2027)]  # 2017-18 ... 2026-27
RAW = pathlib.Path("data/raw")


def descargar() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for t in TEMPORADAS:
        with urllib.request.urlopen(f"{BASE}/{t}/en.1.json", timeout=120) as r:
            (RAW / f"{t}.json").write_bytes(r.read())


def marcador(p: dict):
    """El marcador final viene como {'ft': [a, b]} o como [a, b], según la temporada."""
    s = p.get("score")
    if isinstance(s, dict):
        s = s.get("ft")
    return tuple(s) if isinstance(s, list) and len(s) == 2 else None


def cargar() -> pd.DataFrame:
    """Una fila por partido; `gl` y `gv` vacíos si aún no se juega. Marca a los recién ascendidos."""
    filas, anteriores = [], None
    for t in TEMPORADAS:
        partidos = json.loads((RAW / f"{t}.json").read_text())["matches"]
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


if __name__ == "__main__":
    descargar()
    d = cargar()
    j = d.dropna(subset=["gl"])
    print(f"{len(d)} partidos, {len(j)} jugados, último {j.fecha.max().date()}, pendientes {len(d) - len(j)}")
