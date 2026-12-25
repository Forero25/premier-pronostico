# Pronóstico de la Premier League

Un modelo de Poisson que estima el ataque y la defensa de cada equipo, se evalúa hacia adelante sobre cuatro temporadas y simula el resto de la temporada en curso. Se actualiza cada semana con los resultados nuevos.

**Pregunta.** ¿Qué tan probable es que cada equipo sea campeón, entre al top 4 o descienda, y cuánto se le puede creer a ese número?

## Modelo

Los goles de cada equipo en un partido siguen una Poisson cuya media depende de su ataque, de la defensa del rival, de la localía y de si el equipo acaba de ascender. Los partidos recientes pesan más (decaimiento exponencial) y una penalización ridge encoge hacia el promedio a los equipos con pocos datos.

## Evaluación, fijada de antemano

- **Selección:** la vida media del decaimiento y la penalización se eligen solo con 2020-21 y 2021-22.
- **Prueba:** 2022-23 a 2025-26, 1.520 partidos que no intervienen en ninguna elección.
- **Hacia adelante:** en cada fecha de partidos el modelo se reajusta con lo jugado antes de ese día.
- **Referencia:** las frecuencias históricas de local, empate y visita.
- **Métrica:** ranked probability score (RPS), con intervalo del 95 % por remuestreo de jornadas.

## Rivales

Con el mismo protocolo hacia adelante y sobre los mismos 1.520 partidos (`src/comparaciones.py`):

- **Elo:** un rating por equipo que se actualiza tras cada partido (K = 20, 60 puntos de localía, 1.400 para los que llegan después de 2017-18); una logística ordenada, ajustada en validación, convierte la diferencia en probabilidades.
- **Dixon y Coles (1997):** corrige la Poisson en los marcadores bajos con un parámetro ρ estimado en validación.
- **Poisson sin decaimiento:** el mismo modelo con todos los partidos pesando igual, para medir cuánto aporta el decaimiento.

- **Mercado** (`src/mercado.py`): las cuotas de cierre de football-data.co.uk (promedio de casas), sin el margen por el método proporcional. Uso autorizado por Joseph Buchdahl el 30 de noviembre de 2026; solo se publican agregados (`publicado/mercado.json`), nunca las cuotas. Resultado: el mercado gana (RPS 0,1947 contra 0,2034; diferencia 0,0087, IC 95 % 0,0058 a 0,0116), y el peso del modelo en una combinación elegida en validación es 0 %. Robustez: método de Shin y cuotas de Pinnacle.

**Trayectoria:** la probabilidad de campeón tras cada jornada de 2025-26, con el modelo reajustado solo con lo jugado hasta ese punto.

Los resultados están en `publicado/evaluacion.json` y el pronóstico en `publicado/pronostico.json`.

## Resultado

Cifras de `publicado/evaluacion.json`. En los 1.520 partidos de prueba (2022-23 a 2025-26), pronosticados hacia adelante:

- **Le gana a la referencia:** RPS de 0,2034 contra 0,2317 de las frecuencias históricas; diferencia −0,0282 (IC del 95 %: −0,0346 a −0,0222). Log loss de 0,9863 contra 1,0688. El favorito del modelo acierta el 52,5 % de los partidos.
- **Empata con Elo y con Dixon y Coles:** Elo queda en 0,2033 (diferencia −0,00008, IC −0,00304 a 0,00288) y Dixon y Coles en 0,2034; ninguno se separa.
- **El decaimiento sí aporta:** sin él, el RPS sube a 0,2062 (diferencia 0,00275, IC 0,00158 a 0,00384).
- **Pierde contra el mercado** (ver «Rivales»).

| Temporada | RPS del modelo | RPS de la referencia |
|---|---|---|
| 2022-23 | 0,2113 | 0,2297 |
| 2023-24 | 0,1893 | 0,2339 |
| 2024-25 | 0,2017 | 0,2350 |
| 2025-26 | 0,2114 | 0,2280 |

El pronóstico de la temporada en curso cambia cada semana y está en `publicado/pronostico.json`; `publicado/metadata.json` dice hasta qué fecha hay resultados.

Artículo: [ES](https://nicolasforero.pages.dev/escritos/premier-pronostico/) · [EN](https://nicolasforero.pages.dev/en/writing/premier-league-forecast/).

## Correrlo

Requiere Python 3.13 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run pytest -q
uv run python -m src.correr    # descarga, evalúa, simula y escribe publicado/ (minuto y medio)
```

La semilla es fija (`SEMILLA = 2026`): con los mismos datos, los resultados se repiten.

## Limitaciones

- Solo usa marcadores. No sabe de lesiones, fichajes, cambios de técnico ni calidad de las ocasiones. Por eso pierde contra las cuotas de cierre y no sirve para apostar.
- Los equipos recién ascendidos sin historia en la liga se estiman con muy pocos partidos; su pronóstico es el más frágil.
- La rejilla de hiperparámetros es gruesa: vida media de 180, 365, 730 y 1.460 días y penalización de 0,0005, 0,002, 0,008 y 0,032. Hasta diciembre de 2026 tenía solo las tres primeras de cada una y la elección (730 días, 0,008) quedaba en su borde; con la ampliación queda en el interior y no cambia (RPS de validación 0,20961; los vecinos nuevos dan 0,20968 y 0,21269). `publicado/evaluacion.json` dice en `elegido.en_borde` si vuelve a pasar.
- Depende de dos fuentes abiertas: openfootball (calendario y temporadas pasadas) y la matriz de resultados de Wikipedia (marcadores de la temporada en curso, porque openfootball dejó de actualizarla en septiembre de 2026). Donde las dos tienen el mismo partido deben coincidir, o el pipeline se detiene. `publicado/metadata.json` dice hasta qué fecha hay resultados y cuántos partidos se cruzaron.

Datos y licencia: ver [DATA.md](DATA.md).
