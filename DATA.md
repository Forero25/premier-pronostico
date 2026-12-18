# Datos

| | |
| --- | --- |
| Fuente | openfootball/football.json |
| Repositorio | https://github.com/openfootball/football.json |
| Contenido | Calendario y marcadores de la Premier League, 2017-18 a 2026-27 |
| Licencia | CC0 1.0, dominio público |

La temporada 2017-18 solo se usa para saber qué equipos ascendieron en 2018-19.

Los resultados no salen de football-data.co.uk, porque prefiero fuentes con licencia abierta explícita.

## Cuotas de cierre: football-data.co.uk

| | |
| --- | --- |
| Fuente | football-data.co.uk (Joseph Buchdahl) |
| Contenido | Cuotas de cierre de la Premier League (promedio de casas, `AvgC*`, y Pinnacle, `PSC*`), 2020-21 a 2025-26 |
| Uso | Autorizado por Joseph Buchdahl por correo el 30 de noviembre de 2026, para usar las cuotas de cierre como referencia del modelo publicando solo métricas agregadas |

Su política general limita el uso a particulares, apuestas personales o investigación académica, con descargas manuales o automáticas ligeras, y lo excluye de proyectos comerciales y de entrenamiento de IA. Por eso:

- Solo se descargan las seis temporadas cerradas que se necesitan, una vez; quedan en `data/cuotas/`, que no se versiona, y el flujo las guarda en caché.
- No se redistribuyen los archivos ni las cuotas de ningún partido. Se publican solo agregados (`publicado/mercado.json`): RPS, log loss, intervalos y calibración del modelo y del mercado.
- Cada partido se cruza con openfootball por equipos, y los marcadores de las dos fuentes deben coincidir en todos.

## Temporada en curso: Wikipedia

openfootball dejó de subir marcadores de 2026-27 después del 20 de septiembre de 2026. Los marcadores de la temporada en curso se toman de la matriz de resultados del artículo «2026–27 Premier League» de la Wikipedia en inglés, por su API (`action=parse`), con un User-Agent que identifica el proyecto. Los marcadores son hechos; el texto de Wikipedia está bajo licencia CC BY-SA 4.0. Las fechas siguen saliendo del calendario de openfootball, porque la matriz no las trae. En los partidos que tienen las dos fuentes, los marcadores deben coincidir (`coinciden_con_openfootball` en `publicado/metadata.json`).

La descarga revisa cada archivo antes de guardarlo: cada temporada de openfootball debe traer 380 partidos con fecha, jornada y equipos, y la página de Wikipedia, la matriz de 20 equipos (si la API responde con un error, la corrida se detiene con su mensaje). Los cortes de red y los errores 5xx o 429 se reintentan; un 404 no.
