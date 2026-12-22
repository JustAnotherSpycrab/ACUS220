# ACUS220 – Catálogo de detecciones de aves (BirdNET)
#PRUEBA 


## Estructura

```
ACUS220/
├── audio/            # grabaciones .wav (no se suben a Git)
├── output/           # un CSV por audio, generado por BirdNET (no se sube)
├── scripts/
│   ├── birdnet-start.py        # procesa los audios con BirdNET (GPU)
│   ├── catalogo_prueba.py      # catálogo: inventario, carga y búsqueda
│   └── consolidar_parquet.py   # (opcional) exporta todo a un .parquet
├── catalogo.db       # base de datos del catálogo (PRUEBA)
└── requirements.txt
```

Los nombres de audio deben seguir `SITIO_AAAAMMDD_HHMMSS.wav`
(ej. `TN01_20221219_100000.wav`) para obtener sitio, fecha y hora.

## Requisitos!!!!!!!

- Windows con GPU NVIDIA y driver reciente.
- Python con un entorno virtual.
- Instalación de dependencias (incluye las DLL de CUDA/cuDNN vía pip):

```
pip install -r requirements.txt
```

> Debe estar instalado `onnxruntime-gpu` y **no** `onnxruntime` (entran en conflicto).

## Flujo de trabajo

Ejecutar desde la carpeta del proyecto  siempre en este orden:

```
# 1. Inventario: registra qué audios existen
python scripts\catalogo_prueba.py scan

# 2. Procesar con BirdNET (genera un CSV por audio en output\)
python scripts\birdnet-start.py

# 3. Cargar los resultados a la base de datos
python scripts\catalogo_prueba.py ingest
```

Al agregar audios nuevos se repiten los mismos 3 pasos: cada uno trabaja solo
con lo nuevo, sin duplicar.

## Consultas

```
python scripts\catalogo_prueba.py resumen
python scripts\catalogo_prueba.py buscar --especie "tapaculo" --min-conf 0.6
python scripts\catalogo_prueba.py buscar --sitio TN01 --desde 2022-12-19 --hasta 2022-12-20
```

Filtros de `buscar`: `--especie` (nombre común o científico), `--sitio`,
`--desde`, `--hasta` (AAAA-MM-DD), `--min-conf`, `--limit` (por defecto 50).
En los resultados, `inicio_s` es el segundo dentro del audio donde ocurre la detección.

## HAY QUE PROBAR

```
# Probar con pocos audios y medir rendimiento
python scripts\birdnet-start.py --limit 10

# Leer los audios desde otra carpeta (p. ej. el NAS)
python scripts\catalogo_prueba.py scan --audio-dir Z:\ruta\audios
python scripts\birdnet-start.py --audio-dir Z:\ruta\audios

# Exportar todo a un archivo .parquet (opcional, requiere pyarrow)
python scripts\consolidar_parquet.py
```

## Empezar de cero

Borrar `catalogo.db` y los CSV de `output\`.

## Problemas frecuentes (gracias claude por hacer este resmen)

| Mensaje | Causa y solución |
|---|---|
| `cudnn64_9.dll ... error 2` / `Failed to load cublas...dll` | Faltan las DLL de CUDA/cuDNN: `pip install --upgrade "onnxruntime-gpu[cuda,cudnn]"`. |
| `can't open file ... No such file` | Ejecutar desde la raíz del proyecto y escribir `scripts\` antes del nombre. |
| `required: cmd` | Falta el comando: `scan`, `ingest`, `buscar` o `resumen`. |
| `sin audio en inventario` al ejecutar `ingest` | Ejecutar primero `scan`. |
| `No reconozco las columnas ...` | El CSV tiene otro formato; ajustar `CANDIDATAS` en el script del catálogo. |

## Notas

- `catalogo.db` debe quedar en un disco local, no en una carpeta compartida de red.
- Cambiar `CONFIDENCE_THRESHOLD` en `birdnet-start.py` no reprocesa audios que ya
  tienen CSV: borrar esos CSV o poner `OMITIR_PROCESADOS = False`.
