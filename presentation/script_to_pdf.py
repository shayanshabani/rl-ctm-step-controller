"""presenter_script.md -> presenter_script.pdf (tiny Markdown subset -> HTML -> LibreOffice).

  .venv/bin/python presentation/script_to_pdf.py <path to pptx skill scripts dir>
"""
import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "presenter_script.md", HERE / "presenter_script.html"


def inline(s):
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


body = []
for block in SRC.read_text().split("\n\n"):
    b = block.strip()
    if not b:
        continue
    if b == "---":
        body.append("<hr>")
    elif b.startswith("## "):
        head, *rest = b.split("\n")
        body.append(f"<h2>{inline(head[3:].strip())}</h2>")
        if rest:
            body.append(f'<p class="t">{inline(" ".join(r.strip() for r in rest))}</p>')
    elif b.startswith("# "):
        body.append(f"<h1>{inline(b[2:])}</h1>")
    else:
        body.append("<p>" + "<br>".join(inline(l.rstrip()) for l in b.split("\n")) + "</p>")

OUT.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><style>
body {{ font-family: Calibri, Carlito, sans-serif; font-size: 12pt; line-height: 1.4; color: #1c2333; }}
h1 {{ font-family: Cambria, Caladea, serif; font-size: 20pt; color: #141b2d; }}
h2 {{ font-family: Cambria, Caladea, serif; font-size: 14pt; color: #2A78D6; margin: 16pt 0 2pt; }}
p.t {{ color: #6b7280; margin: 0 0 4pt; }}
code {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 10.5pt; }}
</style></head><body>{''.join(body)}</body></html>""")

soffice = Path(sys.argv[1]) / "office" / "soffice.py"
subprocess.run([sys.executable, str(soffice), "--headless", "--convert-to", "pdf:writer_web_pdf_Export",
                "--outdir", str(HERE), str(OUT)], check=True)
OUT.unlink()
print("wrote", HERE / "presenter_script.pdf")
