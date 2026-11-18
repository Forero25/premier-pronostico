"""Evalúa el modelo hacia adelante y pronostica la temporada en curso. Escribe publicado/.

Diseño fijado de antemano:
- Hiperparámetros elegidos solo con las temporadas de validación (2020-21 y 2021-22).
- Prueba en 2022-23 a 2025-26, que no intervienen en ninguna elección.
- En cada fecha de partidos el modelo se reajusta con lo jugado antes de ese día.
- Referencia: las frecuencias históricas de local, empate y visita hasta ese día.
"""
import itertools
import json
import pathlib

import numpy as np
import pandas as pd

from src import datos
from src.modelo import Modelo, log_loss, resultado, rps

SEMILLA = 2026
VALIDACION = ["2020-21", "2021-22"]
PRUEBA = ["2022-23", "2023-24", "2024-25", "2025-26"]
REJILLA = list(itertools.product([180, 365, 730], [0.0005, 0.002, 0.008]))  # vida media en días, ridge
SIMULACIONES = 20_000
SALIDA = pathlib.Path("publicado")


def hacia_adelante(df: pd.DataFrame, temporadas: list[str], vida: float, alpha: float) -> pd.DataFrame:
    """Predice cada fecha de las temporadas dadas con un modelo que solo vio partidos anteriores."""
    jugados = df.dropna(subset=["gl"])
    partes = []
    for dia, grupo in jugados[jugados.temporada.isin(temporadas)].groupby("fecha"):
        antes = jugados[jugados.fecha < dia]
        p = Modelo(vida, alpha).ajustar(antes, dia).probabilidades(grupo)
        r_antes = resultado(antes)
        base = np.tile(np.bincount(r_antes, minlength=3) / len(r_antes), (len(grupo), 1))
        r = resultado(grupo)
        partes.append(pd.DataFrame({"temporada": grupo.temporada.to_numpy(), "jornada": grupo.jornada.to_numpy(), "resultado": r,
                                    "p_local": p[:, 0], "p_empate": p[:, 1], "p_visita": p[:, 2],
                                    "rps": rps(p, r), "ll": log_loss(p, r), "rps_base": rps(base, r), "ll_base": log_loss(base, r)}))
    return pd.concat(partes, ignore_index=True)


def ic_por_jornada(t: pd.DataFrame, col_a: str, col_b: str, reps: int = 2000) -> list[float]:
    """Intervalo del 95 % para la diferencia media, remuestreando jornadas completas."""
    rng = np.random.default_rng(SEMILLA)
    g = t.assign(d=t[col_a] - t[col_b]).groupby(["temporada", "jornada"]).d.agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    sims = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [float(np.quantile(sims, 0.025)), float(np.quantile(sims, 0.975))]


def calibracion(t: pd.DataFrame, cubos: int = 8) -> list[dict]:
    """Junta las tres probabilidades de cada partido y compara lo predicho con lo ocurrido."""
    p = t[["p_local", "p_empate", "p_visita"]].to_numpy().ravel()
    o = np.eye(3)[t.resultado.to_numpy()].ravel()
    c = pd.DataFrame({"p": p, "o": o})
    c["cubo"] = pd.qcut(c.p, cubos)
    g = c.groupby("cubo", observed=True).agg(predicho=("p", "mean"), observado=("o", "mean"), casos=("o", "size"))
    return [{"predicho": round(float(a), 4), "observado": round(float(b), 4), "casos": int(n)} for a, b, n in g.to_numpy()]


def simular(df: pd.DataFrame, vida: float, alpha: float) -> tuple[pd.DataFrame, dict]:
    actual = datos.TEMPORADAS[-1]
    jugados, temporada = df.dropna(subset=["gl"]), df[df.temporada == actual]
    hechos, pendientes = temporada.dropna(subset=["gl"]), temporada[temporada.gl.isna()]
    corte = jugados.fecha.max()
    m = Modelo(vida, alpha).ajustar(jugados, corte)
    equipos = sorted(set(temporada.local) | set(temporada.visita))
    i = {e: k for k, e in enumerate(equipos)}
    pts, dg, gf, pj = (np.zeros(len(equipos)) for _ in range(4))
    for l, v, a, b in zip(hechos.local, hechos.visita, hechos.gl, hechos.gv):
        pts[i[l]] += 3 * (a > b) + (a == b); pts[i[v]] += 3 * (b > a) + (a == b)
        dg[i[l]] += a - b; dg[i[v]] += b - a; gf[i[l]] += a; gf[i[v]] += b; pj[i[l]] += 1; pj[i[v]] += 1
    rng = np.random.default_rng(SEMILLA)
    ml, mv = m.goles_esperados(pendientes)
    P, D, G = (np.tile(x, (SIMULACIONES, 1)) for x in (pts, dg, gf))
    for l, v, a, b in zip(pendientes.local, pendientes.visita, rng.poisson(ml, (SIMULACIONES, len(ml))).T, rng.poisson(mv, (SIMULACIONES, len(mv))).T):
        P[:, i[l]] += 3 * (a > b) + (a == b); P[:, i[v]] += 3 * (b > a) + (a == b)
        D[:, i[l]] += a - b; D[:, i[v]] += b - a; G[:, i[l]] += a; G[:, i[v]] += b
    # Desempate de la liga: puntos, diferencia de gol, goles a favor; después, sorteo.
    clave = P * 1e6 + (D + 500) * 1e3 + G + rng.random(P.shape)
    puesto = (-clave).argsort(1).argsort(1) + 1
    tabla = pd.DataFrame({"equipo": equipos, "pj": pj.astype(int), "puntos": pts.astype(int), "puntos_esperados": P.mean(0),
                          "p_campeon": (puesto == 1).mean(0), "p_top4": (puesto <= 4).mean(0), "p_descenso": (puesto >= 18).mean(0),
                          "ascendido": [bool(temporada.loc[temporada.local == e, "local_ascendido"].iloc[0]) for e in equipos]})
    info = {"temporada": actual, "datos_hasta": str(corte.date()), "jornadas_completas": int(hechos.groupby("jornada").size().eq(10).sum()),
            "partidos_jugados": int(len(hechos)), "partidos_pendientes": int(len(pendientes)), "simulaciones": SIMULACIONES,
            "localia": round(float(np.exp(m.reg.coef_[0])), 4), "ascendido_ataque": round(float(np.exp(m.reg.coef_[1])), 4),
            "ascendido_defensa": round(float(np.exp(m.reg.coef_[2])), 4)}
    return tabla.sort_values("puntos_esperados", ascending=False), info


def main() -> None:
    datos.descargar()
    df, control = datos.cargar()
    print(json.dumps(control, ensure_ascii=False))
    seleccion = []
    for vida, alpha in REJILLA:
        v = hacia_adelante(df, VALIDACION, vida, alpha)
        seleccion.append({"vida_media": vida, "alpha": alpha, "rps": round(float(v.rps.mean()), 5)})
    mejor = min(seleccion, key=lambda s: s["rps"])
    vida, alpha = mejor["vida_media"], mejor["alpha"]

    t = hacia_adelante(df, PRUEBA, vida, alpha)
    media = lambda c: round(float(t[c].mean()), 4)
    por_temporada = [{"temporada": k, "partidos": int(len(g)), "rps": round(float(g.rps.mean()), 4), "rps_base": round(float(g.rps_base.mean()), 4)} for k, g in t.groupby("temporada")]
    favorito = t[["p_local", "p_empate", "p_visita"]].to_numpy().argmax(1)
    tabla, info = simular(df, vida, alpha)

    SALIDA.mkdir(exist_ok=True)
    escribir = lambda n, d: (SALIDA / n).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    escribir("evaluacion.json", {
        "seleccion": seleccion, "elegido": {"vida_media": vida, "alpha": alpha},
        "prueba": {"temporadas": PRUEBA, "partidos": int(len(t)), "rps": media("rps"), "rps_base": media("rps_base"),
                   "log_loss": media("ll"), "log_loss_base": media("ll_base"),
                   "rps_menos_base": {"diferencia": round(float((t.rps - t.rps_base).mean()), 4), "ic95": [round(x, 4) for x in ic_por_jornada(t, "rps", "rps_base")]},
                   "acierto_del_favorito": round(float((favorito == t.resultado).mean()), 4),
                   "frecuencias": {k: round(float((t.resultado == i).mean()), 4) for i, k in enumerate(["local", "empate", "visita"])}},
        "por_temporada": por_temporada, "calibracion": calibracion(t)})
    escribir("pronostico.json", json.loads(tabla.round(4).to_json(orient="records", force_ascii=False)))
    escribir("metadata.json", {"fuente": "openfootball/football.json (CC0) y Wikipedia (CC BY-SA 4.0)", "semilla": SEMILLA, **info, **control,
                               "partidos_historicos": int(df.gl.notna().sum()), "primera_temporada": datos.TEMPORADAS[1]})
    print(json.dumps({"elegido": mejor, "seleccion": seleccion, "info": info}, ensure_ascii=False))
    print(json.dumps(json.loads((SALIDA / "evaluacion.json").read_text())["prueba"], ensure_ascii=False))
    print(por_temporada)
    print(tabla.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
