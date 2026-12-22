"""
Catálogo de detecciones de BirdNET (SQLite).

Comandos:
    python catalogo.py scan                                 # inventario de los .wav de ./audio (recursivo)
    python catalogo.py scan    --audio-dir Z:\\audios        # o de otra carpeta (p. ej. el NAS)
    python catalogo.py ingest                               # carga los CSV de ./output
    python catalogo.py buscar  --especie "zorzal" --min-conf 0.6 --desde 2022-12-01
    python catalogo.py resumen

Opciones comunes: --db RUTA (por defecto catalogo.db en la carpeta del proyecto).

Flujo: scan -> (birdnet-start.py genera CSV) -> ingest -> buscar.
Todos los comandos son incrementales: se pueden repetir sin duplicar datos.
"""
import os
import re
import sys
import wave
import sqlite3
import argparse
import contextlib
from datetime import datetime

import pandas as pd

def _carpeta_proyecto():
    """Si este archivo está en una carpeta 'scripts', el proyecto es la carpeta de arriba."""
    aqui = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(aqui) if os.path.basename(aqui).lower() == "scripts" else aqui


BASE_DIR = _carpeta_proyecto()
DB_DEFECTO = os.path.join(BASE_DIR, "catalogo.db")
AUDIO_DIR_DEF = os.path.join(BASE_DIR, "audio")
CSV_DIR_DEF = os.path.join(BASE_DIR, "output")

ESQUEMA = """
CREATE TABLE IF NOT EXISTS audios (
    id            INTEGER PRIMARY KEY,
    ruta_rel      TEXT NOT NULL UNIQUE,   -- relativa a la carpeta raíz del NAS (con /)
    nombre        TEXT NOT NULL,          -- nombre sin extensión
    sitio         TEXT,
    fecha_hora    TEXT,                   -- 'YYYY-MM-DD HH:MM:SS' (sale del nombre)
    tamano_bytes  INTEGER,
    mtime_ns      INTEGER,
    duracion_s    REAL,
    estado        TEXT NOT NULL DEFAULT 'pendiente',   -- pendiente | procesado
    csv_mtime_ns  INTEGER,                -- versión del CSV ya cargada
    n_detecciones INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_audios_nombre      ON audios(nombre);
CREATE INDEX IF NOT EXISTS ix_audios_sitio_fecha ON audios(sitio, fecha_hora);

CREATE TABLE IF NOT EXISTS detecciones (
    id                 INTEGER PRIMARY KEY,
    audio_id           INTEGER NOT NULL REFERENCES audios(id),
    inicio_s           REAL,
    fin_s              REAL,
    especie_cientifica TEXT,
    especie_comun      TEXT,
    confianza          REAL
);
CREATE INDEX IF NOT EXISTS ix_det_audio    ON detecciones(audio_id);
CREATE INDEX IF NOT EXISTS ix_det_cientif  ON detecciones(especie_cientifica);
CREATE INDEX IF NOT EXISTS ix_det_comun    ON detecciones(especie_comun);
CREATE INDEX IF NOT EXISTS ix_det_conf     ON detecciones(confianza);
"""

# Nombres de columna que se aceptan en los CSV (en minúsculas)
CANDIDATAS = {
    "inicio":     ["start_time", "start", "start_s", "begin_time", "inicio"],
    "fin":        ["end_time", "end", "end_s", "fin"],
    "cientifica": ["scientific_name", "scientific", "species_name", "species", "label"],
    "comun":      ["common_name", "common", "nombre_comun"],
    "confianza":  ["confidence", "score", "conf", "confianza"],
}

PATRON_NOMBRE = re.compile(r"^(?P<sitio>.+?)_(?P<f>\d{8})_(?P<h>\d{6})$")


def conectar(ruta_db):
    con = sqlite3.connect(ruta_db)
    con.executescript(ESQUEMA)
    return con


# ------------------------------------------------------------------ scan ----
def parsear_nombre(nombre):
    """TN01_20221219_100000 -> ('TN01', '2022-12-19 10:00:00'); None si no encaja."""
    m = PATRON_NOMBRE.match(nombre)
    if not m:
        return None, None
    try:
        dt = datetime.strptime(m["f"] + m["h"], "%Y%m%d%H%M%S")
    except ValueError:
        return m["sitio"], None
    return m["sitio"], dt.strftime("%Y-%m-%d %H:%M:%S")


def duracion_wav(ruta):
    try:
        with contextlib.closing(wave.open(ruta, "rb")) as f:
            return f.getnframes() / float(f.getframerate())
    except Exception:
        return None


def cmd_scan(args):
    con = conectar(args.db)
    raiz = os.path.abspath(args.audio_dir)
    if not os.path.isdir(raiz):
        sys.exit(f"❌ No existe la carpeta: {raiz}")

    existentes = {r[0]: (r[1], r[2]) for r in
                  con.execute("SELECT ruta_rel, tamano_bytes, mtime_ns FROM audios")}
    nuevos = modificados = vistos = 0

    for carpeta, _, archivos in os.walk(raiz):
        for archivo in archivos:
            if not archivo.lower().endswith(".wav"):
                continue
            ruta = os.path.join(carpeta, archivo)
            rel = os.path.relpath(ruta, raiz).replace("\\", "/")
            try:
                st = os.stat(ruta)
            except OSError:
                continue
            vistos += 1
            if rel in existentes:
                if existentes[rel] == (st.st_size, st.st_mtime_ns):
                    continue
                dur = duracion_wav(ruta) if args.duracion else None
                con.execute("UPDATE audios SET tamano_bytes=?, mtime_ns=?, duracion_s=?, "
                            "estado='pendiente' WHERE ruta_rel=?",
                            (st.st_size, st.st_mtime_ns, dur, rel))
                modificados += 1
            else:
                nombre = os.path.splitext(archivo)[0]
                sitio, fecha_hora = parsear_nombre(nombre)
                dur = duracion_wav(ruta) if args.duracion else None
                con.execute("INSERT INTO audios (ruta_rel, nombre, sitio, fecha_hora, "
                            "tamano_bytes, mtime_ns, duracion_s) VALUES (?,?,?,?,?,?,?)",
                            (rel, nombre, sitio, fecha_hora, st.st_size, st.st_mtime_ns, dur))
                nuevos += 1
            if vistos % 2000 == 0:
                con.commit()
                print(f"  ... {vistos} archivos revisados", flush=True)
    con.commit()

    total, sin_fecha = con.execute(
        "SELECT COUNT(*), SUM(fecha_hora IS NULL) FROM audios").fetchone()
    print(f"📋 Inventario: {nuevos} nuevos | {modificados} modificados | {total} audios en total")
    if sin_fecha:
        print(f"⚠️ {sin_fecha} audios no siguen el formato SITIO_AAAAMMDD_HHMMSS (sin sitio/fecha).")


# ---------------------------------------------------------------- ingest ----
def mapear_columnas(df):
    originales = {str(c).strip().lower(): c for c in df.columns}
    mapa = {}
    for campo, opciones in CANDIDATAS.items():
        for op in opciones:
            if op in originales:
                mapa[campo] = originales[op]
                break
    faltan = [c for c in ("inicio", "fin", "cientifica", "confianza") if c not in mapa]
    if faltan:
        raise ValueError(
            f"No reconozco las columnas {faltan}. Columnas del CSV: {list(df.columns)}. "
            "Ajusta CANDIDATAS en catalogo.py."
        )
    return mapa


def a_segundos(serie):
    num = pd.to_numeric(serie, errors="coerce")
    if num.notna().all() or serie.empty:
        return num

    def hms(v):  # 'HH:MM:SS(.mmm)'
        try:
            p = str(v).split(":")
            return sum(float(x) * 60 ** i for i, x in enumerate(reversed(p)))
        except ValueError:
            return None
    return serie.map(hms)


def filas_desde_csv(ruta, audio_id):
    try:
        df = pd.read_csv(ruta)
    except pd.errors.EmptyDataError:
        return []
    if df.empty:
        return []
    m = mapear_columnas(df)
    ini, fin = a_segundos(df[m["inicio"]]), a_segundos(df[m["fin"]])
    conf = pd.to_numeric(df[m["confianza"]], errors="coerce")
    cient = df[m["cientifica"]].astype(str)
    if "comun" in m:
        comun = df[m["comun"]].astype(str)
    elif cient.str.contains("_", regex=False).any():
        # formato 'Género especie_Nombre común'
        partes = cient.str.split("_", n=1, expand=True)
        cient = partes[0]
        comun = partes[1] if partes.shape[1] > 1 else pd.Series([None] * len(df))
    else:
        comun = pd.Series([None] * len(df))
    return [
        (audio_id,
         None if pd.isna(i) else float(i),
         None if pd.isna(f) else float(f),
         c, (None if pd.isna(k) else k),
         None if pd.isna(p) else float(p))
        for i, f, c, k, p in zip(ini, fin, cient, comun, conf)
    ]


def cmd_ingest(args):
    con = conectar(args.db)
    csv_dir = os.path.abspath(args.csv_dir)
    if not os.path.isdir(csv_dir):
        sys.exit(f"❌ No existe la carpeta: {csv_dir}")

    por_nombre = {}
    for id_, nombre, csv_m in con.execute("SELECT id, nombre, csv_mtime_ns FROM audios"):
        por_nombre.setdefault(nombre, []).append((id_, csv_m))

    cargados = sin_cambios = sin_audio = ambiguos = errores = filas_total = 0
    csvs = sorted(f for f in os.listdir(csv_dir)
                  if f.lower().endswith(".csv") and not f.lower().endswith(".tmp.csv"))

    for i, archivo in enumerate(csvs, 1):
        nombre = os.path.splitext(archivo)[0]
        coincidencias = por_nombre.get(nombre, [])
        if not coincidencias:
            sin_audio += 1
            continue
        if len(coincidencias) > 1:
            ambiguos += 1
            print(f"⚠️ {archivo}: hay {len(coincidencias)} audios con ese nombre; se omite.")
            continue
        audio_id, csv_m_previo = coincidencias[0]
        ruta = os.path.join(csv_dir, archivo)
        mtime = os.stat(ruta).st_mtime_ns
        if csv_m_previo == mtime:
            sin_cambios += 1
            continue
        try:
            filas = filas_desde_csv(ruta, audio_id)
        except ValueError as e:
            sys.exit(f"❌ {archivo}: {e}")
        except Exception as e:
            errores += 1
            print(f"⚠️ {archivo}: {e}")
            continue
        with con:  # transacción por audio: reemplaza lo anterior de ese audio
            con.execute("DELETE FROM detecciones WHERE audio_id=?", (audio_id,))
            con.executemany("INSERT INTO detecciones (audio_id, inicio_s, fin_s, "
                            "especie_cientifica, especie_comun, confianza) VALUES (?,?,?,?,?,?)", filas)
            con.execute("UPDATE audios SET estado='procesado', csv_mtime_ns=?, n_detecciones=? "
                        "WHERE id=?", (mtime, len(filas), audio_id))
        cargados += 1
        filas_total += len(filas)
        if i % 500 == 0:
            print(f"  ... {i}/{len(csvs)} CSV revisados", flush=True)

    print(f"📥 CSV cargados: {cargados} ({filas_total} detecciones) | sin cambios: {sin_cambios} | "
          f"sin audio en inventario: {sin_audio} | ambiguos: {ambiguos} | con error: {errores}")
    if sin_audio:
        print("   ℹ️ Ejecuta primero 'scan' para que el inventario conozca esos audios.")


# ---------------------------------------------------------------- buscar ----
def cmd_buscar(args):
    con = conectar(args.db)
    cond, params = [], []
    if args.especie:
        cond.append("(d.especie_cientifica LIKE ? OR d.especie_comun LIKE ?)")
        params += [f"%{args.especie}%"] * 2
    if args.sitio:
        cond.append("a.sitio = ?")
        params.append(args.sitio)
    if args.desde:
        cond.append("a.fecha_hora >= ?")
        params.append(args.desde)
    if args.hasta:
        cond.append("a.fecha_hora <= ?")
        params.append(args.hasta + " 23:59:59")
    if args.min_conf is not None:
        cond.append("d.confianza >= ?")
        params.append(args.min_conf)
    where = ("WHERE " + " AND ".join(cond)) if cond else ""
    sql = f"""
        SELECT a.sitio, a.fecha_hora, d.inicio_s, d.fin_s, d.especie_comun,
               d.especie_cientifica, ROUND(d.confianza, 3) AS confianza, a.ruta_rel
        FROM detecciones d JOIN audios a ON a.id = d.audio_id
        {where}
        ORDER BY d.confianza DESC
        LIMIT ?"""
    df = pd.read_sql_query(sql, con, params=params + [args.limit])
    if df.empty:
        print("Sin resultados.")
    else:
        with pd.option_context("display.width", 250, "display.max_colwidth", 60):
            print(df.to_string(index=False))


# --------------------------------------------------------------- resumen ----
def cmd_resumen(args):
    con = conectar(args.db)
    print("== Audios por estado ==")
    for estado, n in con.execute("SELECT estado, COUNT(*) FROM audios GROUP BY estado"):
        print(f"  {estado}: {n}")
    total_det = con.execute("SELECT COUNT(*) FROM detecciones").fetchone()[0]
    print(f"\n== Detecciones: {total_det} ==")
    print("\n== Top 10 especies ==")
    for cient, comun, n in con.execute(
            "SELECT especie_cientifica, especie_comun, COUNT(*) c FROM detecciones "
            "GROUP BY 1, 2 ORDER BY c DESC LIMIT 10"):
        print(f"  {n:>8}  {comun or ''} ({cient})")
    print("\n== Audios por sitio ==")
    for sitio, n in con.execute("SELECT COALESCE(sitio,'(sin sitio)'), COUNT(*) FROM audios "
                                "GROUP BY 1 ORDER BY 2 DESC"):
        print(f"  {sitio}: {n}")


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Catálogo de detecciones de BirdNET.")
    ap.add_argument("--db", default=DB_DEFECTO, help="Ruta de la base SQLite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="Inventario de audios (recursivo)")
    p.add_argument("--audio-dir", default=AUDIO_DIR_DEF, help="Por defecto: carpeta audio del proyecto")
    p.add_argument("--duracion", action="store_true", help="Lee la duración de cada WAV (más lento por red)")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("ingest", help="Carga los CSV de BirdNET a la base")
    p.add_argument("--csv-dir", default=CSV_DIR_DEF, help="Por defecto: carpeta output del proyecto")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("buscar", help="Consulta detecciones")
    p.add_argument("--especie", help="Texto del nombre común o científico")
    p.add_argument("--sitio")
    p.add_argument("--desde", help="AAAA-MM-DD")
    p.add_argument("--hasta", help="AAAA-MM-DD")
    p.add_argument("--min-conf", type=float)
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(fn=cmd_buscar)

    p = sub.add_parser("resumen", help="Estadísticas generales")
    p.set_defaults(fn=cmd_resumen)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
