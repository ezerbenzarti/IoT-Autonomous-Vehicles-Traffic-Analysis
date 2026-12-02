"""Convert notebook_src.py (cells separated by '# %%') into analyse_trafic.ipynb."""
import re
from pathlib import Path

import nbformat

src = Path("notebook_src.py").read_text(encoding="utf-8")
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    if block.startswith(" [markdown]"):
        body = block.split("\n", 1)[1]
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(block.split("\n", 1)[1].strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                      "language": "python"}})
nbformat.write(nb, "analyse_trafic.ipynb")
print(f"{len(cells)} cellules -> analyse_trafic.ipynb")
