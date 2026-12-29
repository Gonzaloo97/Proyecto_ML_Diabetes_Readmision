"""Comprueba que los resultados guardados no han cambiado (huellas SHA-256).

Sustituye a `sha256sum -c results/huellas_sha256.txt`, que en Windows puede dar
falsos errores: si git convierte los finales de línea LF a CRLF, los bytes del
fichero cambian aunque su contenido sea el mismo. Por eso, en los ficheros de
texto, se calcula la huella después de volver a convertir CRLF en LF.
(El fichero .gitattributes ya evita esa conversión en clones nuevos.)
"""
import hashlib
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
HUELLAS = RAIZ / "results" / "huellas_sha256.txt"
TEXTO = {".csv", ".txt", ".json", ".md"}


def huella(ruta):
    datos = ruta.read_bytes()
    if ruta.suffix in TEXTO:
        datos = datos.replace(b"\r\n", b"\n")
    return hashlib.sha256(datos).hexdigest()


def leer_huellas():
    pares = []
    for linea in HUELLAS.read_text().splitlines():
        if linea.strip():
            valor, nombre = linea.split(maxsplit=1)
            pares.append((valor, nombre.lstrip("*")))
    return pares


@pytest.mark.parametrize("esperada,nombre", leer_huellas())
def test_resultado_guardado_sin_cambios(esperada, nombre):
    assert huella(RAIZ / nombre) == esperada, f"{nombre} ha cambiado"
