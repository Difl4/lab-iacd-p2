"""The experiments as web pages: every folder's README rendered (pandoc), a report.html written for the folders that
have none of their own, and index.html, every experiment on one page to read straight through (the full animated
reports open in place, loaded only when opened).

    python experiments/build_pages.py

Needs pandoc. A report.html is only written where none exists or where this script wrote it before (it carries the
generator mark); a folder's own report.html (from its report.py) is never touched.
"""
import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = '<meta name="generator" content="experiments/build_pages.py">'

CSS = """
:root { --fg:#1d2433; --muted:#5b6578; --line:#dfe3ea; --bg:#ffffff; --side:#f5f7fa; --accent:#2c5fb3; }
* { box-sizing: border-box; }
body { margin:0; font:16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--fg); background:var(--bg); }
main { max-width: 980px; margin: 0 auto; padding: 24px 32px 80px; }
h1 { font-size: 1.7em; margin: 1.2em 0 .4em; } h2 { font-size: 1.3em; margin-top: 1.6em; }
h3 { font-size: 1.1em; } a { color: var(--accent); }
code { background:#f0f2f6; padding:.05em .3em; border-radius:4px; font-size:.92em; }
pre { background:#f0f2f6; padding:12px; overflow:auto; border-radius:6px; } pre code { background:none; padding:0; }
table { border-collapse: collapse; margin: 1em 0; font-size: .92em; display:block; overflow-x:auto; }
th, td { border:1px solid var(--line); padding:5px 9px; text-align:left; vertical-align:top; }
th { background: var(--side); }
img { max-width: 100%; }
.experiment { border-top: 3px solid var(--line); margin-top: 3em; padding-top: .5em; }
.folder { color: var(--muted); font-family: ui-monospace, monospace; font-size: .85em; }
details.report { margin: 1.5em 0; border:1px solid var(--line); border-radius:8px; }
details.report > summary { cursor:pointer; padding:10px 14px; font-weight:600; background:var(--side); border-radius:8px; }
details.report iframe { width:100%; height:85vh; border:0; border-top:1px solid var(--line); }
.layout { display:flex; }
nav.side { position:sticky; top:0; height:100vh; overflow:auto; width:300px; flex:none; background:var(--side);
           border-right:1px solid var(--line); padding:16px 12px; font-size:.86em; }
nav.side input { width:100%; padding:6px 8px; margin-bottom:10px; border:1px solid var(--line); border-radius:6px; }
nav.side a { display:block; padding:3px 6px; color:var(--fg); text-decoration:none; border-radius:4px; }
nav.side a:hover { background:#e6ebf3; } nav.side .date { color:var(--muted); font-family:ui-monospace,monospace; }
@media (max-width: 900px) { nav.side { display:none; } }
"""


def render(md_path, prefix=""):
    """The README as an HTML fragment; heading ids carry `prefix` so many READMEs can share one page."""
    args = ["pandoc", "-f", "gfm", "-t", "html", "--wrap=none"]
    if prefix:
        args.append(f"--id-prefix={prefix}")
    return subprocess.run(args, input=md_path.read_text(), capture_output=True, text=True, check=True).stdout


def rebase(fragment, folder, prefix):
    """Links of a folder's README made to work from experiments/: relative paths get the folder in front, anchors
    the page's prefix."""
    def fix(m):
        attr, url = m.group(1), m.group(2)
        if url.startswith("#"):
            return f'{attr}="#{prefix}{url[1:]}"'
        if re.match(r"^[a-z]+:|^/", url):
            return m.group(0)
        return f'{attr}="{folder}/{url}"'
    return re.sub(r'(href|src)="([^"]*)"', fix, fragment)


def title_of(fragment, fallback):
    m = re.search(r"<h1[^>]*>(.*?)</h1>", fragment, re.S)
    return re.sub("<[^>]+>", "", m.group(1)).strip() if m else fallback


def page(title, body, extra_head=""):
    return (f"<!DOCTYPE html>\n<html lang=\"pt\">\n<head>\n<meta charset=\"utf-8\">\n{MARK}\n"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{html.escape(title)}</title>\n"
            f"<style>{CSS}</style>\n{extra_head}</head>\n<body>\n{body}\n</body>\n</html>\n")


def folders(root=None):
    return sorted(p.parent for p in (root or HERE).glob("*/README.md"))


def own_report(folder):
    r = folder / "report.html"
    return r.exists() and MARK not in r.read_text(errors="ignore")[:2000]


def write_folder_pages(root=None):
    written = []
    for f in folders(root):
        if own_report(f):
            continue
        frag = render(f / "README.md")
        back = '<p><a href="../index.html">← todas as experiências</a></p>'
        (f / "report.html").write_text(page(title_of(frag, f.name), f"<main>{back}\n{frag}\n{back}</main>"))
        written.append(f.name)
    return written


def write_index(root=None):
    root = root or HERE
    nav, sections = [], []
    intro = render(root / "README.md", "index-")
    names = {f.name for f in folders(root)}
    intro = re.sub(r'href="([^"#/]+)/?"', lambda m: f'href="#{re.sub(r"[^a-z0-9]+", "-", m.group(1).lower())}-top"'
                   if m.group(1) in names else m.group(0), intro)        # a folder's link: its section on this page
    sections.append(f'<section id="index">{intro}</section>')
    for f in folders(root):
        prefix = re.sub(r"[^a-z0-9]+", "-", f.name.lower()) + "-"
        frag = rebase(render(f / "README.md", prefix), f.name, prefix)
        title = title_of(frag, f.name)
        frag = re.sub(r"<h1[^>]*>.*?</h1>", "", frag, count=1, flags=re.S)
        report = ""
        if own_report(f):
            report = (f'<details class="report"><summary>Relatório completo, com as partidas animadas '
                      f'(<a href="{f.name}/report.html">abrir à parte</a>)</summary>'
                      f'<iframe loading="lazy" data-src="{f.name}/report.html" title="{html.escape(title)}"></iframe>'
                      f'</details>')
        date = f.name[:10] if f.name[:4].isdigit() else ""
        sections.append(f'<section class="experiment" id="{prefix}top"><div class="folder">{f.name}</div>'
                        f'<h1>{title}</h1>\n{frag}\n{report}</section>')
        nav.append(f'<a href="#{prefix}top" data-text="{html.escape((f.name + " " + title).lower())}">'
                   f'<span class="date">{date}</span> {html.escape(title)}</a>')
    script = """<script>
document.querySelectorAll('details.report').forEach(d => d.addEventListener('toggle', () => {
  const f = d.querySelector('iframe'); if (d.open && !f.src) f.src = f.dataset.src; }));
document.getElementById('filter').addEventListener('input', e => {
  const q = e.target.value.toLowerCase();
  document.querySelectorAll('nav.side a[data-text]').forEach(a => a.style.display = a.dataset.text.includes(q) ? '' : 'none'); });
</script>"""
    body = ('<div class="layout"><nav class="side"><input id="filter" placeholder="filtrar experiências…">'
            '<a href="#index"><b>Resumo e índice</b></a>' + "".join(nav) + '</nav>'
            '<main>' + "\n".join(sections) + '</main></div>' + script)
    (root / "index.html").write_text(page("Experiências — the-gummy-bears", body))
    return len(nav)


if __name__ == "__main__":
    print("folder pages written:", ", ".join(write_folder_pages()) or "none")
    print("index.html:", write_index(), "experiments")
