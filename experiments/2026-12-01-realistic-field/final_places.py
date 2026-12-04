"""Where every seat of the final field (v3) finishes: the agent under test's arm "deployed" (the submitted agent), every
game of every run directory given, one game per seed, mean place with a 95% interval, next to the team's tournament
place (field_seats.TARGET, typed here so the script needs no agent tree).

    python final_places.py DIR [DIR ...] > results/calibration_final.txt
"""
import glob
import json
import statistics as st
import sys

TARGET = {"MotoGPt": 5.44, "MCP": 5.94, "Encurralados": 6.32, "ihavenomouthbutimustscream": 6.88, "aarv_the_legacy": 7.09,
          "carreta_furacao_ai": 7.89, "por_definir_ia": 8.20, "tron_labs": 8.21, "TronGame": 8.40, "Tronyaty": 9.21,
          "AAA": 9.74, "TronAI": 9.77, "overfit_squad": 10.46, "expired_licence": 10.75, "PIN": 12.02}
games = {}
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/seed_*.json"):
        g = json.load(open(f))
        games[g["seeds"][0]] = g
places = {}
for g in games.values():
    for name, r in zip(g["lineup"], g["results"][0]):
        places.setdefault(name.split(":")[1], []).append(r["rank"])
print(f"{len(games)} games (distinct seeds) from {len(sys.argv) - 1} directories")
print(f"{'seat':32s} {'n':>4s} {'place':>6s} {'+-95%':>6s} {'tournament':>10s}")
for seat, v in sorted(places.items(), key=lambda kv: st.mean(kv[1])):
    tgt = TARGET.get(seat.removeprefix("team_"))
    print(f"{seat:32s} {len(v):4d} {st.mean(v):6.2f} {1.96 * st.stdev(v) / len(v) ** .5:6.2f} "
          f"{'6.8-7.0' if seat == 'deployed' else f'{tgt:.2f}':>10s}")
