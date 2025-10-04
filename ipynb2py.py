import nbformat
from nbconvert import PythonExporter

# 讀 notebook
with open("adl-hw1-model2.ipynb") as f:
    nb = nbformat.read(f, as_version=4)

# 轉成 .py
exporter = PythonExporter()
source, _ = exporter.from_notebook_node(nb)

with open("adl-hw1-model2.py", "w") as f:
    f.write(source)
