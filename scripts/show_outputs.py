import sys, nbformat
nb = nbformat.read(sys.argv[1], 4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        t = None
        if o.output_type == "stream": t = o.text
        elif o.output_type in ("execute_result", "display_data") and "text/plain" in o.data and "image/png" not in o.data: t = o.data["text/plain"]
        elif o.output_type == "error": t = "ERROR " + o.ename + o.evalue
        if t: print(f"--- cell {i} ---\n{t[:int(sys.argv[2]) if len(sys.argv)>2 else 2500]}")
