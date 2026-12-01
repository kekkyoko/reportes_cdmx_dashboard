"""Genera la versión pública de los datos que usa el dashboard (con DuckDB).

Uso:  python prepare_data.py datos2023.csv

Minimización de datos: se eliminan folio, colonia y código postal; la edad se
convierte en rangos y las coordenadas se redondean a 2 decimales (~1 km).
"""
import sys

import duckdb

ruta = sys.argv[1] if len(sys.argv) > 1 else "datos2023.csv"
salida = "data/reportes_cdmx_publico.csv.gz"

con = duckdb.connect()

# El archivo escribe los faltantes como el texto NA y trae BOM; se lee todo como texto
# y se convierte con TRY_CAST para que un valor mal formado no detenga la carga.
con.execute(f"""
    COPY (
        WITH crudo AS (
            SELECT * FROM read_csv('{ruta}', header = true, delim = ',', quote = '"', escape = '"',
                                   strict_mode = false, all_varchar = true, nullstr = 'NA')
        )
        SELECT CAST(fecha_solicitud AS DATE)                                AS fecha_solicitud,
               hour(CAST(hora_solicitud AS TIME))                           AS hora,
               tipo_de_entrada,
               tema_solicitud,
               sexo,
               CASE WHEN TRY_CAST(edad AS INTEGER) IS NULL OR TRY_CAST(edad AS INTEGER) <= 0
                         OR TRY_CAST(edad AS INTEGER) > 120 THEN NULL
                    WHEN TRY_CAST(edad AS INTEGER) <= 17 THEN '<18'
                    WHEN TRY_CAST(edad AS INTEGER) <= 29 THEN '18-29'
                    WHEN TRY_CAST(edad AS INTEGER) <= 44 THEN '30-44'
                    WHEN TRY_CAST(edad AS INTEGER) <= 59 THEN '45-59'
                    ELSE '60+' END                                          AS rango_edad,
               (TRY_CAST(edad AS INTEGER) IS NOT NULL
                AND (TRY_CAST(edad AS INTEGER) <= 0 OR TRY_CAST(edad AS INTEGER) > 120)) AS edad_invalida,
               COALESCE(upper(trim(strip_accents(alcaldia_solicitud))),
                        upper(trim(strip_accents(alcaldia_catalogo))))      AS alcaldia,
               estatus,
               date_diff('day', CAST(fecha_solicitud AS DATE), TRY_CAST(fecha_concluido AS DATE)) AS dias_atencion,
               round(TRY_CAST(latitud AS DOUBLE), 2)                        AS latitud,
               round(TRY_CAST(longitud AS DOUBLE), 2)                       AS longitud
        FROM crudo
    ) TO '{salida}' (FORMAT CSV, HEADER, COMPRESSION gzip)
""")

filas = con.execute(f"SELECT count(*) FROM read_csv('{salida}')").fetchall()[0][0]
print(f"{filas:,} filas guardadas en {salida}")
