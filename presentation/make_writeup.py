"""Render writeup.md to writeup.pdf (2 pages, with the party figure). Needs the `markdown` package and Google Chrome.
usage: python presentation/make_writeup.py writeup.md /tmp/writeup.html "$PWD/presentation/fig_party.png"
       "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer \
           --print-to-pdf="$PWD/writeup.pdf" file:///tmp/writeup.html
"""
import sys, markdown, pathlib
src, out, fig = sys.argv[1], sys.argv[2], sys.argv[3]
md = pathlib.Path(src).read_text()
body = markdown.markdown(md, extensions=["tables"])
body = body.replace("<h2>Limitations and next steps</h2>",
    f'<figure><img src="{fig}"><figcaption>Own-party advantage by independence band (50 members each; 95% CIs). '
    'The most independent members sound like neither party.</figcaption></figure><h2>Limitations and next steps</h2>')
css = """@page { size: Letter; margin: 0.6in 0.65in; }
body { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 9.6pt; line-height: 1.36; color: #1a1a1a; }
h1 { font-size: 16pt; margin: 0 0 4px; } h2 { font-size: 11.5pt; margin: 11px 0 3px; }
p { margin: 4px 0; } ul { margin: 4px 0; padding-left: 18px; } li { margin: 2px 0; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6px 0; }
th, td { border-bottom: 1px solid #ddd; padding: 3px 6px; text-align: left; } th { border-bottom: 1.5px solid #888; }
figure { margin: 4px auto; text-align: center; } figure img { width: 60%; }
figcaption { font-size: 8.5pt; color: #555; } em { color: #444; }"""
pathlib.Path(out).write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>A Mirror, Not a Monolith</title><style>{css}</style></head><body>{body}</body></html>")
