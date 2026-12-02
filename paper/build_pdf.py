import markdown, pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "manuscript.md"
OUT_HTML = HERE / "fragilerefusal_paper.html"

text = SRC.read_text(encoding="utf-8")
lines = text.split("\n")
title = lines[0].lstrip("# ").strip()
# second block: bold subtitle line(s) before first ##
subtitle_lines = []
for ln in lines[1:]:
    s = ln.strip()
    if s.startswith("## "):
        break
    if s and not s.startswith("---"):
        subtitle_lines.append(s)
subtitle_md = " ".join(subtitle_lines)
subtitle = markdown.markdown(subtitle_md).strip()
if subtitle.startswith("<p>") and subtitle.endswith("</p>"):
    subtitle = subtitle[3:-4]

# strip title block from body
body_lines = []
skip = True
for ln in lines:
    if ln.startswith("## "):
        skip = False
    if not skip:
        body_lines.append(ln)
body = "\n".join(body_lines)

html_body = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])

# demote h2->h3 styling handled in CSS; keep as is
html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
@page {{ size: letter; margin: 0.62in 0.68in; }}
* {{ box-sizing: border-box; }}
body {{
  font-family: Georgia, 'Times New Roman', serif;
  font-size: 8.7pt; line-height: 1.24; color: #111;
  max-width: 100%; margin: 0; padding: 0;
}}
h1.paper-title {{
  font-size: 14pt; line-height: 1.18; margin: 0 0 2.5pt; text-align: left;
}}
.subtitle {{ font-size: 7.9pt; color: #333; margin-bottom: 10pt;
  border-bottom: 1.5pt solid #111; padding-bottom: 7pt; }}
h2 {{
  font-size: 9.8pt; margin: 7pt 0 3pt; text-transform: uppercase;
  letter-spacing: 0.4pt; border-bottom: 0.6pt solid #999; padding-bottom: 1.5pt;
}}
h3 {{ font-size: 8.9pt; margin: 5.5pt 0 1.5pt; font-style: italic; }}
p {{ margin: 0 0 2.5pt; text-align: justify; hyphens: auto; }}
ul {{ margin: 0 0 2.5pt 14pt; padding: 0; }}
li {{ margin-bottom: 1.5pt; }}
table {{
  border-collapse: collapse; width: 100%; margin: 3pt 0 4pt;
  font-size: 7.9pt; line-height: 1.2;
}}
th, td {{ border: 0.6pt solid #777; padding: 1.5pt 3pt; text-align: left;
  vertical-align: top; }}
th {{ background: #efefef; font-weight: bold; }}
code {{ font-family: 'Consolas', monospace; font-size: 7.6pt;
  background: #f2f2f2; padding: 0 1.5pt; }}
strong {{ color: #000; }}
hr {{ display: none; }}
</style></head><body>
<h1 class="paper-title">{title}</h1>
<div class="subtitle">{subtitle}</div>
{html_body}
</body></html>"""

OUT_HTML.write_text(html, encoding="utf-8")
print("wrote", OUT_HTML)
