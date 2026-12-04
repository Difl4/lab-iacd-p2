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

# The main line: the experiments that built the submitted agent (or now decide how we measure and what comes next),
# in order, each with what it gave. Folders not here are experiments tested and not adopted, or context.
MAIN_LINE = [
    ("2026-11-04-rooms-and-solver", "o solver do fim de jogo: enche a região quando o rider fica isolado"),
    ("2026-11-09-gen3-recipe", "Expert Iteration: a net1 guia a procura; as gerações seguintes não a passaram"),
    ("2026-11-12-opponent-model", "os adversários simulados por uma tabela ajustada às outras equipas (1,13 lugares)"),
    ("2026-11-13-foveated-mlp", "uma rede que vê o tabuleiro distante, treinada no valor de cada jogada"),
    ("2026-11-20-root-prior", "essa MLP na raiz, mais forte no início, e uma árvore para os 8 núcleos: submetido a 25 Nov"),
    ("2026-12-01-realistic-field", "o campo que imita as 15 equipas: como medimos desde 1 Dez"),
    ("2026-12-03-root-seeds", "a média de 20 sementes na raiz (0,89 lugares): submetido a 4 Dez; com a vista do que cada peça do agente vê, turno a turno"),
    ("2026-12-04-future-work", "o que ficou por fazer: dados melhores para a MLP e o AlphaZero"),
]
TOURNAMENT = ("tournament",)        # folders whose name contains this: the official tournament days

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
.mainline { border:2px solid var(--accent); border-radius:10px; padding:14px 18px; margin:1.5em 0; background:#f3f7fd; }
.mainline h2 { margin-top:0; } .mainline ol { margin:0; padding-left:0; list-style:none; counter-reset:step; }
.mainline li { counter-increment:step; position:relative; padding:6px 0 6px 40px; border-left:2px solid #b9cdee; margin-left:13px; }
.mainline li::before { content:counter(step); position:absolute; left:-14px; top:4px; width:26px; height:26px; border-radius:50%;
  background:var(--accent); color:#fff; font-weight:700; text-align:center; line-height:26px; font-size:.85em; }
.mainline li a { font-weight:600; }
.experiment.main { border-top-color: var(--accent); }
.badge { display:inline-block; font-size:.78em; font-weight:700; padding:2px 9px; border-radius:12px; margin-right:6px; }
.badge.main { background:var(--accent); color:#fff; } .badge.tour { background:#b8860b; color:#fff; }
.badge.other { background:#e4e8ee; color:var(--muted); }
.banner { background:#eef3fb; border-left:4px solid var(--accent); padding:8px 12px; margin:.6em 0 1em; border-radius:0 6px 6px 0; }
nav.side a.main { font-weight:700; } nav.side a.main .dot { color:var(--accent); }
nav.side a.tour .dot { color:#b8860b; } nav.side a.other { color:var(--muted); } nav.side .dot { margin-right:3px; }
nav.side label { display:block; margin:-4px 0 10px; color:var(--muted); }
nav.side input[type=checkbox] { width:auto; margin:0 6px 0 2px; padding:0; vertical-align:middle; }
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
    step = {name: (k + 1, what) for k, (name, what) in enumerate(MAIN_LINE) if name in names}
    pid = lambda name: re.sub(r"[^a-z0-9]+", "-", name.lower()) + "-"
    titles = {f.name: title_of(render(f / "README.md"), f.name) for f in folders(root) if f.name in step}
    line = "".join(f'<li><a href="#{pid(n)}top">{html.escape(titles[n])}</a><br>{html.escape(w)}</li>'
                   for n, (k, w) in sorted(step.items(), key=lambda x: x[1][0]))
    mainline = ('<div class="mainline"><h2>A linha principal</h2><p>As experiências que construíram o agente submetido, '
                'por ordem; as outras são ideias testadas que não entraram (marcadas a cinzento) e os dias do torneio '
                '(a dourado).</p><ol>' + line + '</ol></div>') if step else ""
    h1 = re.search(r"</h1>", intro)
    intro = intro[:h1.end()] + mainline + intro[h1.end():] if h1 else mainline + intro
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
        if f.name in step:
            kind, badge = "main", f'<span class="badge main">linha principal · {step[f.name][0]}</span>'
            banner = f'<div class="banner"><b>Na linha principal:</b> {html.escape(step[f.name][1])}</div>'
        elif any(w in f.name for w in TOURNAMENT):
            kind, badge, banner = "tour", '<span class="badge tour">torneio oficial</span>', ""
        else:
            kind, badge, banner = "other", '<span class="badge other">testada, não entrou</span>', ""
        sections.append(f'<section class="experiment {kind}" id="{prefix}top"><div class="folder">{badge}{f.name}</div>'
                        f'<h1>{title}</h1>\n{banner}{frag}\n{report}</section>')
        dot = f"{step[f.name][0]}." if kind == "main" else "★" if kind == "tour" else "·"
        nav.append(f'<a class="{kind}" href="#{prefix}top" data-text="{html.escape((f.name + " " + title).lower())}">'
                   f'<span class="dot">{dot}</span><span class="date">{date}</span> {html.escape(title)}</a>')
    script = """<script>
document.querySelectorAll('details.report').forEach(d => d.addEventListener('toggle', () => {
  const f = d.querySelector('iframe'); if (d.open && !f.src) f.src = f.dataset.src; }));
function filt() {
  const q = document.getElementById('filter').value.toLowerCase(), only = document.getElementById('only').checked;
  document.querySelectorAll('nav.side a[data-text]').forEach(a =>
    a.style.display = a.dataset.text.includes(q) && (!only || a.classList.contains('main')) ? '' : 'none');
  document.querySelectorAll('section.experiment').forEach(s =>
    s.style.display = !only || s.classList.contains('main') ? '' : 'none'); }
document.getElementById('filter').addEventListener('input', filt);
document.getElementById('only').addEventListener('change', filt);
</script>"""
    body = ('<div class="layout"><nav class="side"><input id="filter" placeholder="filtrar experiências…"><label><input type="checkbox" id="only"> só a linha principal</label>'
            '<a href="#index"><b>Resumo e índice</b></a>' + "".join(nav) + '</nav>'
            '<main>' + "\n".join(sections) + '</main></div>' + script)
    (root / "index.html").write_text(page("Experiências — the-gummy-bears", body))
    return len(nav)


if __name__ == "__main__":
    print("folder pages written:", ", ".join(write_folder_pages()) or "none")
    print("index.html:", write_index(), "experiments")
