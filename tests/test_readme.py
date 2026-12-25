"""Las cifras del README salen de publicado/evaluacion.json y publicado/mercado.json.

El 16-dic-2026 la corrida semanal recalculó la evaluación (con la rejilla ampliada) y el README siguió con las cifras
anteriores en cuatro lugares: la temporada 2022-23, la diferencia con Elo, el intervalo sin decaimiento y el RPS de
validación de la rejilla. Esta prueba compara el texto con los JSON publicados para que no vuelva a pasar en silencio.
"""
import json
import pathlib

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[1]
README = (RAIZ / "README.md").read_text(encoding="utf-8")
EV = json.loads((RAIZ / "publicado" / "evaluacion.json").read_text(encoding="utf-8"))
ME = json.loads((RAIZ / "publicado" / "mercado.json").read_text(encoding="utf-8"))
MODELOS = {m["modelo"]: m for m in EV["comparacion"]["modelos"]}


def co(x: float, decimales: int) -> str:
    """Número con coma decimal y signo menos tipográfico, como en el README."""
    return f"{x:.{decimales}f}".replace("-", "−").replace(".", ",")


def rps_validacion(vida_media, alpha):
    return next(s["rps"] for s in EV["seleccion"] if s["vida_media"] == vida_media and s["alpha"] == alpha)


def test_formato():
    assert co(-0.0282, 4) == "−0,0282" and co(0.00384, 5) == "0,00384"


@pytest.mark.parametrize("texto", [
    lambda: f"RPS de {co(EV['prueba']['rps'], 4)} contra {co(EV['prueba']['rps_base'], 4)} de las frecuencias históricas",
    lambda: f"diferencia {co(EV['prueba']['rps_menos_base']['diferencia'], 4)} (IC del 95 %: "
            f"{co(EV['prueba']['rps_menos_base']['ic95'][0], 4)} a {co(EV['prueba']['rps_menos_base']['ic95'][1], 4)})",
    lambda: f"Log loss de {co(EV['prueba']['log_loss'], 4)} contra {co(EV['prueba']['log_loss_base'], 4)}",
    lambda: f"acierta el {co(EV['prueba']['acierto_del_favorito'] * 100, 1)} %",
    lambda: f"Elo queda en {co(MODELOS['elo']['rps'], 4)} (diferencia {co(MODELOS['elo']['rps_menos_poisson'], 5)}, "
            f"IC {co(MODELOS['elo']['ic95'][0], 5)} a {co(MODELOS['elo']['ic95'][1], 5)})",
    lambda: f"Dixon y Coles en {co(MODELOS['dixon_coles']['rps'], 4)}",
    lambda: f"sube a {co(MODELOS['poisson_sin_decaimiento']['rps'], 4)} (diferencia "
            f"{co(MODELOS['poisson_sin_decaimiento']['rps_menos_poisson'], 5)}, IC "
            f"{co(MODELOS['poisson_sin_decaimiento']['ic95'][0], 5)} a {co(MODELOS['poisson_sin_decaimiento']['ic95'][1], 5)})",
    lambda: f"el mercado gana (RPS {co(ME['mercado']['rps'], 4)} contra {co(ME['modelo']['rps'], 4)}; diferencia "
            f"{co(ME['modelo_menos_mercado']['rps'], 4)}, IC 95 % {co(ME['modelo_menos_mercado']['ic95'][0], 4)} a "
            f"{co(ME['modelo_menos_mercado']['ic95'][1], 4)})",
    lambda: f"el peso del modelo en una combinación elegida en validación es {ME['combinacion']['peso_modelo'] * 100:.0f} %",
    lambda: f"({EV['elegido']['vida_media']} días, {co(EV['elegido']['alpha'], 3)})",
    lambda: f"RPS de validación {co(rps_validacion(EV['elegido']['vida_media'], EV['elegido']['alpha']), 5)}; los vecinos "
            f"nuevos dan {co(rps_validacion(1460, EV['elegido']['alpha']), 5)} y {co(rps_validacion(EV['elegido']['vida_media'], 0.032), 5)}",
], ids=["rps", "diferencia_base", "log_loss", "acierto", "elo", "dixon_coles", "sin_decaimiento", "mercado",
        "combinacion", "elegido", "rejilla"])
def test_cifra_del_readme(texto):
    assert texto() in README


def test_partidos_de_prueba():
    n = EV["prueba"]["partidos"]
    assert n == ME["partidos"] == sum(t["partidos"] for t in EV["por_temporada"])
    assert f"{n:,}".replace(",", ".") + " partidos" in README


def test_tabla_por_temporada():
    for t in EV["por_temporada"]:
        assert f"| {t['temporada']} | {co(t['rps'], 4)} | {co(t['rps_base'], 4)} |" in README
