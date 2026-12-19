"""El modelo contra el mercado: cuotas de cierre de football-data.co.uk.

Uso autorizado por Joseph Buchdahl (football-data.co.uk) el 30 de noviembre de 2026 para este proyecto:
las cuotas se usan como referencia y solo se publican métricas agregadas, nunca las cuotas ni los archivos.

- Descarga ligera: solo temporadas cerradas (validación y prueba), una vez; quedan en data/cuotas/, que no se
  versiona y que el flujo guarda en caché. Ninguna corrida semanal vuelve a pedirlas.
- Cruce partido a partido por fecha y equipos. Los nombres se emparejan por los partidos que comparten, no con
  una lista escrita a mano, y los marcadores de las dos fuentes deben coincidir en todos los partidos.
- Probabilidades del mercado: cuota de cierre promedio de las casas (AvgC*), sin el margen de la casa por el
  método proporcional. Robustez: el método de Shin y la cuota de cierre de Pinnacle (PSC*), donde exista.
- Combinación: promedio ponderado de modelo y mercado, con el peso elegido en las temporadas de validación.
"""
import collections
import io
import json
import pathlib
import time

import numpy as np
import pandas as pd

from src import wikipedia
from src.modelo import log_loss, rps

CUOTAS = pathlib.Path("data/cuotas")
COLUMNAS = {"promedio": ["AvgCH", "AvgCD", "AvgCA"], "pinnacle": ["PSCH", "PSCD", "PSCA"]}


def codigo(temporada: str) -> str:
    """'2022-23' -> '2223', el formato de las direcciones de football-data."""
    return temporada[2:4] + temporada[5:7]


PARTIDOS_TEMPORADA = 380  # 20 equipos, todos contra todos de local y de visita
NECESARIAS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", *COLUMNAS["promedio"]]


def validar(contenido: bytes, temporada: str) -> None:
    """Detiene la descarga si el archivo no es el CSV de una temporada cerrada con cuotas de cierre.

    Una temporada ya descargada no se vuelve a pedir: sin esta revisión, una página de error o un archivo a medias
    quedaba en la caché para siempre y solo fallaba después, al cruzar con los partidos."""
    try:
        d = pd.read_csv(io.StringIO(contenido.decode("latin-1")))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise SystemExit(f"football-data {temporada}: no es un CSV legible ({e})")
    faltan = [c for c in NECESARIAS if c not in d.columns]
    if faltan:
        raise SystemExit(f"football-data {temporada}: faltan las columnas {faltan}")
    n = int(d["HomeTeam"].notna().sum())
    if n != PARTIDOS_TEMPORADA:
        raise SystemExit(f"football-data {temporada}: {n} partidos, se esperaban {PARTIDOS_TEMPORADA} (¿temporada abierta?)")


def descargar(temporadas: list[str], pedir=wikipedia.pedir) -> None:
    """Baja cada temporada una sola vez, con reintentos (wikipedia.pedir), y la guarda solo si pasa validar()."""
    CUOTAS.mkdir(parents=True, exist_ok=True)
    for t in temporadas:
        destino = CUOTAS / f"E0_{codigo(t)}.csv"
        if destino.exists() and destino.stat().st_size > 0:
            continue  # temporada cerrada ya descargada: no se vuelve a pedir
        contenido = pedir(f"https://www.football-data.co.uk/mmz4281/{codigo(t)}/E0.csv")
        validar(contenido, t)
        temporal = destino.with_suffix(".parcial")
        temporal.write_bytes(contenido)
        temporal.replace(destino)
        time.sleep(2)


def leer(temporada: str) -> pd.DataFrame:
    raw = (CUOTAS / f"E0_{codigo(temporada)}.csv").read_bytes().decode("latin-1")
    d = pd.read_csv(io.StringIO(raw)).dropna(subset=["HomeTeam"])
    d["fecha"] = pd.to_datetime(d.Date, dayfirst=True)
    d["temporada"] = temporada
    return d


def emparejar_nombres(fd: pd.DataFrame, of: pd.DataFrame) -> dict:
    """Empareja los nombres de football-data con los de openfootball por los partidos que comparten fecha.

    Cada par (local de football-data, local de openfootball) del mismo día suma un voto; cada equipo se queda
    con el nombre con más votos. Exige que el emparejamiento sea uno a uno.
    """
    votos = collections.defaultdict(collections.Counter)
    por_dia = of.groupby("fecha")
    for dia, g in fd.groupby("fecha"):
        if dia not in por_dia.groups:
            continue
        o = por_dia.get_group(dia)
        for a, b in zip(g.HomeTeam, g.AwayTeam):
            for x, y in zip(o.local, o.visita):
                votos[a][x] += 1
                votos[b][y] += 1
    mapa = {k: c.most_common(1)[0][0] for k, c in votos.items()}
    if len(set(mapa.values())) != len(mapa):
        raise ValueError(f"Emparejamiento de nombres ambiguo: {mapa}")
    return mapa


def cruzar(pred: pd.DataFrame, temporadas: list[str]) -> pd.DataFrame:
    """Une a cada predicción del modelo las cuotas de cierre del mismo partido y verifica el marcador."""
    partes = []
    for t in temporadas:
        fd, of = leer(t), pred[pred.temporada == t]
        mapa = emparejar_nombres(fd, of)
        fd = fd.assign(local=fd.HomeTeam.map(mapa), visita=fd.AwayTeam.map(mapa))
        cols = ["local", "visita", "FTHG", "FTAG"] + [c for v in COLUMNAS.values() for c in v if c in fd.columns]
        m = of.merge(fd[cols], on=["local", "visita"], how="left", validate="one_to_one")
        if m.FTHG.isna().any():
            raise ValueError(f"{t}: {int(m.FTHG.isna().sum())} partidos sin cuotas")
        if not ((m.FTHG.astype(int) == m.gl.astype(int)) & (m.FTAG.astype(int) == m.gv.astype(int))).all():
            raise ValueError(f"{t}: los marcadores de football-data y openfootball no coinciden")
        partes.append(m)
    return pd.concat(partes, ignore_index=True)


def proporcional(cuotas: np.ndarray) -> np.ndarray:
    q = 1 / cuotas
    return q / q.sum(1, keepdims=True)


def shin(cuotas: np.ndarray, iteraciones: int = 60) -> np.ndarray:
    """Método de Shin (1993): reparte el margen suponiendo una fracción z de apostadores con información."""
    q = 1 / cuotas
    s = q.sum(1, keepdims=True)
    lo, hi = np.zeros((len(q), 1)), np.full((len(q), 1), 0.4)
    for _ in range(iteraciones):
        z = (lo + hi) / 2
        p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))
        mas = p.sum(1, keepdims=True) > 1
        lo, hi = np.where(mas, z, lo), np.where(mas, hi, z)
    p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))
    return p / p.sum(1, keepdims=True)


def ic_jornada(d: pd.DataFrame, x: np.ndarray, reps: int = 2000, semilla: int = 2026) -> list[float]:
    """Intervalo del 95 % de una diferencia media, remuestreando jornadas completas."""
    g = d.assign(x=x).groupby(["temporada", "jornada"]).x.agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(semilla).integers(0, len(g), size=(reps, len(g)))
    s = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [round(float(np.quantile(s, 0.025)), 5), round(float(np.quantile(s, 0.975)), 5)]


def calibracion(p: np.ndarray, r: np.ndarray, cubos: int = 8) -> list[dict]:
    c = pd.DataFrame({"p": p.ravel(), "o": np.eye(3)[r].ravel()})
    c["cubo"] = pd.qcut(c.p, cubos)
    g = c.groupby("cubo", observed=True).agg(predicho=("p", "mean"), observado=("o", "mean"), casos=("o", "size"))
    return [{"predicho": round(float(a), 4), "observado": round(float(b), 4), "casos": int(n)} for a, b, n in g.to_numpy()]


PROBS = ["p_local", "p_empate", "p_visita"]


def evaluar(v: pd.DataFrame, t: pd.DataFrame, validacion: list[str], prueba: list[str]) -> dict:
    descargar(validacion + prueba)
    v, t = cruzar(v, validacion), cruzar(t, prueba)
    r_t, r_v = t.resultado.to_numpy(), v.resultado.to_numpy()
    modelo_t, modelo_v = t[PROBS].to_numpy(), v[PROBS].to_numpy()
    cuotas = lambda d, k: d[COLUMNAS[k]].to_numpy(float)
    mercado_t, mercado_v = proporcional(cuotas(t, "promedio")), proporcional(cuotas(v, "promedio"))

    # Peso del modelo en la combinación, elegido solo con las temporadas de validación.
    pesos = np.round(np.arange(0, 1.0001, 0.05), 2)
    rps_v = [float(rps(w * modelo_v + (1 - w) * mercado_v, r_v).mean()) for w in pesos]
    w = float(pesos[int(np.argmin(rps_v))])
    combinado_t = w * modelo_t + (1 - w) * mercado_t

    rps_mod, rps_mer, rps_comb = rps(modelo_t, r_t), rps(mercado_t, r_t), rps(combinado_t, r_t)
    margen = (1 / cuotas(t, "promedio")).sum(1) - 1
    salida = {
        "fuente": "football-data.co.uk, cuotas de cierre (uso autorizado por Joseph Buchdahl el 30-nov-2026; solo se publican agregados)",
        "partidos": int(len(t)), "temporadas": prueba,
        "margen_medio": round(float(margen.mean()), 4),
        "modelo": {"rps": round(float(rps_mod.mean()), 4), "log_loss": round(float(log_loss(modelo_t, r_t).mean()), 4)},
        "mercado": {"rps": round(float(rps_mer.mean()), 4), "log_loss": round(float(log_loss(mercado_t, r_t).mean()), 4)},
        "modelo_menos_mercado": {"rps": round(float((rps_mod - rps_mer).mean()), 5), "ic95": ic_jornada(t, rps_mod - rps_mer),
                                  "partidos_modelo_mejor": round(float((rps_mod < rps_mer).mean()), 4)},
        "combinacion": {"peso_modelo": w, "validacion": [{"peso": float(p), "rps": round(x, 5)} for p, x in zip(pesos, rps_v)],
                        "rps": round(float(rps_comb.mean()), 4),
                        "menos_mercado": round(float((rps_comb - rps_mer).mean()), 5), "ic95": ic_jornada(t, rps_comb - rps_mer)},
        "por_temporada": [{"temporada": k, "modelo": round(float(rps_mod[g.index].mean()), 4), "mercado": round(float(rps_mer[g.index].mean()), 4),
                           "ic95": ic_jornada(g, (rps_mod - rps_mer)[g.index])} for k, g in t.groupby("temporada")],
        "calibracion_mercado": calibracion(mercado_t, r_t),
        "acierto_favorito": {"modelo": round(float((modelo_t.argmax(1) == r_t).mean()), 4), "mercado": round(float((mercado_t.argmax(1) == r_t).mean()), 4)},
        "robustez": {"shin": round(float(rps(shin(cuotas(t, "promedio")), r_t).mean()), 4)},
    }
    # Pinnacle, solo en los partidos que la traen.
    if set(COLUMNAS["pinnacle"]) <= set(t.columns):
        ok = t[COLUMNAS["pinnacle"]].notna().all(1).to_numpy()
        if ok.sum() > 0:
            pin = proporcional(t.loc[ok, COLUMNAS["pinnacle"]].to_numpy(float))
            salida["robustez"]["pinnacle"] = {"partidos": int(ok.sum()), "rps": round(float(rps(pin, r_t[ok]).mean()), 4),
                                               "modelo_mismos_partidos": round(float(rps_mod[ok].mean()), 4)}
    # Dónde discrepan: partidos en que el modelo y el mercado difieren mucho en la probabilidad del local.
    dif = modelo_t[:, 0] - mercado_t[:, 0]
    grande = np.abs(dif) >= 0.10
    salida["discrepancias"] = {"umbral": 0.10, "partidos": int(grande.sum()),
                               "rps_modelo": round(float(rps_mod[grande].mean()), 4) if grande.any() else None,
                               "rps_mercado": round(float(rps_mer[grande].mean()), 4) if grande.any() else None}
    return salida


if __name__ == "__main__":
    print("Se ejecuta desde src.correr, que le pasa las predicciones del modelo.")
