"""Helper: construye un .ipynb a partir de celdas marcadas con '# %% [md]' / '# %%'."""
import sys
from pathlib import Path

import nbformat as nbf


def construir(fuente: Path, destino: Path) -> None:
    texto = fuente.read_text(encoding="utf-8")
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    bloques = texto.split("\n# %%")
    for b in bloques:
        if not b.strip():
            continue
        es_md = b.startswith(" [md]")
        cuerpo = b.split("\n", 1)[1] if "\n" in b else ""
        cuerpo = cuerpo.strip("\n")
        if es_md:
            lineas = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in cuerpo.splitlines()]
            nb.cells.append(nbf.v4.new_markdown_cell("\n".join(lineas)))
        else:
            nb.cells.append(nbf.v4.new_code_cell(cuerpo))
    nbf.write(nb, destino)


if __name__ == "__main__":
    construir(Path(sys.argv[1]), Path(sys.argv[2]))
