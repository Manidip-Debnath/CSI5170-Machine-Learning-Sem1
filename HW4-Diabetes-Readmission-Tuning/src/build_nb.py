"""Convert percent-format source parts into a single .ipynb (cells tagged 'lib' are reused by the tests)."""
import sys, re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

def parse(text):
    cells, cur, kind, tags = [], [], None, []
    def flush():
        if kind is None: return
        body = "\n".join(cur).strip("\n")
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in body.split("\n"))
            cells.append(new_markdown_cell(body))
        else:
            c = new_code_cell(body)
            if tags: c.metadata["tags"] = tags
            cells.append(c)
    for line in text.split("\n"):
        m = re.match(r"^# %%(.*)$", line)
        if m:
            flush(); cur = []
            rest = m.group(1).strip()
            if rest.startswith("[markdown]"): kind, tags = "markdown", []
            else: kind, tags = "code", rest.split()
        else:
            cur.append(line)
    flush()
    return cells

if __name__ == "__main__":
    out, parts = sys.argv[1], sys.argv[2:]
    nb = new_notebook()
    for p in parts:
        nb.cells += parse(open(p, encoding="utf-8").read())
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.write(nb, out)
    print("cells:", len(nb.cells), "->", out)
