"""Writes report.html: the student's paired games against main's MCTS (the archive's student/* sources, one per student
version; data/import_games.py paired --nets names each run's seats), as tables and real games animated. Prints the
tables to the terminal too.

    python report.py        # writes report.html
"""
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import archive_frames, page, player  # noqa: E402
from tron import archive  # noqa: E402

NAME = {
    "play": "MCTS de main (território nas folhas)",
    "learned-value": "MCTS com o valor aprendido de 10 Nov (value_plugs)",
    "student-u4ctx": "aluno, com o contexto da CNN de raiz",
    "student-u4ctxfs": "aluno + factos + irmãos, contexto da CNN a cada 10 turnos",
    "student-u4ctxfs-cpu": "o mesmo, contexto calculado no CPU a cada 2 turnos",
    "student-u4ctxfs-pt": "o mesmo, contexto de cada turno (rede retreinada)",
    "student-u4fs": "aluno + factos + irmãos, sem contexto",
    "student-r1": "aluno treinado com continuações jogadas (r1)",
    "greedy_space": "greedy_space",
}
COLOUR = {"play": "k5", "learned-value": "k2", "student-u4ctx": "k3", "student-u4ctxfs": "k3", "student-u4ctxfs-cpu": "k3",
          "student-u4ctxfs-pt": "k3", "student-u4fs": "k1", "student-r1": "k4", "greedy_space": "hsl(0, 0%, 55%)"}
STUDIES = [
    ("student/first", "1. O primeiro aluno",
     "O aluno com o contexto da CNN de raiz, contra o MCTS de main e o valor aprendido de 10 Nov."),
    ("student/facts-siblings", "2. Com os factos de espaço e os irmãos",
     "Aprende também a ordenar os filhos de cada jogada; o contexto da CNN calculado a cada 10 turnos."),
    ("student/no-context", "3. Sem o contexto da CNN",
     "As mesmas sementes que a série 2: o contexto ajuda a prever o resultado, mas não a ordenar as jogadas."),
    ("student/cpu-context", "4. Contexto mais fresco, só no CPU", "Contexto a cada 2 turnos, descontado do tempo."),
    ("student/per-turn-context", "5. Contexto de cada turno (72 partidas)",
     "A CNN retreinada para o atraso real das folhas; o aluno sem contexto na mesma partida."),
    ("student/branch-targets", "6. Alvos de continuações jogadas",
     "Treinado com o que agentes reais fizeram a partir das posições, em vez da nossa procura."),
]
T975 = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
        (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def interval(diffs):
    m = st.mean(diffs)
    if len(diffs) < 2:
        return m, float("nan"), float("nan")
    h = next((t for n, t in T975 if len(diffs) - 1 <= n), 1.96) * st.stdev(diffs) / math.sqrt(len(diffs))
    return m, m - h, m + h


def per_arm(row):
    ranks = {}
    for seat, rank in zip(row["seats"], row["ranks"]):
        ranks.setdefault(seat, []).append(rank)
    return {k: st.mean(v) for k, v in ranks.items()}


def swatch(arm):
    c = COLOUR.get(arm, "hsl(0, 0%, 55%)")
    return f'<span class="key" style="background: {c if c.startswith("hsl") else f"var(--{c})"}"></span>'


def table(rows):
    games = [per_arm(r) for r in rows]
    arms = sorted({k for g in games for k in g}, key=lambda a: (a != "play", list(NAME).index(a) if a in NAME else 99))
    out = ["<div class='scroll'><table><tr><th>quem</th><th>lugar médio (1 = primeiro, 17 = último)</th>"
           "<th>lugares ganhos ao MCTS de main por partida, 95%</th></tr>"]
    for a in arms:
        mean = st.mean(g[a] for g in games)
        cell = "—" if a == "play" else "{} [{}; {}]".format(*(num(x, sign=True) for x in interval([g["play"] - g[a] for g in games])))
        out.append(f"<tr><td>{swatch(a)}{NAME.get(a, a)}</td><td>{num(mean)}</td><td>{cell}</td></tr>")
        print(f"  {a:22s} {mean:5.2f}  {cell}")
    return "".join(out) + "</table></div>"


def clip(row, caption):
    colours = {i: COLOUR.get(s, "hsl(0, 0%, 55%)") for i, s in enumerate(row["seats"])}
    g = per_arm(row)
    here = "; ".join(f"{swatch(a)}{NAME.get(a, a)} {num(g[a], 1)}" for a in sorted(g, key=g.get))
    return player(archive_frames(archive.load(row["id"])), colours=colours, per_tick=max(1, row["turns"] // 300),
                  tick_ms=40, caption=f"{caption} Semente {row['seed']}, a partida inteira até todos estarem isolados "
                                      f"({row['turns']} turnos). Lugar médio de cada um: {here}.")


def main():
    body = """
<p class="lead">O MCTS avalia cada folha da procura pelo território. O «aluno» é uma rede treinada no que acontece nas
partidas (o nosso lugar mais tarde) para avaliar as folhas em vez disso. Partidas emparelhadas: 17 riders, 128², 1 s
por jogada, uma árvore num núcleo por lugar, as variantes na mesma partida com 2 <code>greedy_space</code>. Nenhuma
versão chegou ao MCTS de main; o <code>README.md</code> desta pasta tem o que se mediu fora das partidas.</p>
"""
    for source, title, text in STUDIES:
        rows = sorted(archive.query(source=source), key=lambda r: r["seed"])
        if not rows:
            continue
        print(f"\n{source}: {len(rows)} games")
        body += f"<h2>{title} ({len(rows)} partidas)</h2><p>{text}</p>{table(rows)}"
        if source == "student/per-turn-context":
            arm = "student-u4ctxfs-pt"
            gain = lambda r: per_arm(r)["play"] - per_arm(r)[arm]  # noqa: E731
            s = sorted(rows, key=gain)
            for label, row in (("o melhor jogo", s[-1]), ("um jogo mediano", s[len(s) // 2]), ("o pior jogo", s[0])):
                body += clip(row, f"<b>{label} do aluno contra o MCTS</b> (diferença {num(gain(row), 1, sign=True)} lugares).")
    (HERE / "report.html").write_text(page("O aluno: um valor aprendido nas folhas",
                                           "Partidas emparelhadas, 17 riders, 128², 1 s por jogada", body))
    print(f"\nwrote {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
