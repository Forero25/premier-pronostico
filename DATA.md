# Datos

| | |
| --- | --- |
| Fuente | openfootball/football.json |
| Repositorio | https://github.com/openfootball/football.json |
| Contenido | Calendario y marcadores de la Premier League, 2017-18 a 2026-27 |
| Licencia | CC0 1.0, dominio público |

La temporada 2017-18 solo se usa para saber qué equipos ascendieron en 2018-19.

Descarté football-data.co.uk como fuente: su política de uso lo destina a particulares, para apuestas personales o investigación académica, y no a proyectos comerciales ni de entrenamiento de IA. Preferí fuentes con licencia abierta explícita.

## Temporada en curso: Wikipedia

openfootball dejó de subir marcadores de 2026-27 después del 20 de septiembre de 2026. Los marcadores de la temporada en curso se toman de la matriz de resultados del artículo «2026–27 Premier League» de la Wikipedia en inglés, por su API (`action=parse`), con un User-Agent que identifica el proyecto. Los marcadores son hechos; el texto de Wikipedia está bajo licencia CC BY-SA 4.0. Las fechas siguen saliendo del calendario de openfootball, porque la matriz no las trae. En los partidos que tienen las dos fuentes, los marcadores deben coincidir (`coinciden_con_openfootball` en `publicado/metadata.json`).
