"""Is the field realistic (1 Dec)? Calibration games (session_field.py, one test seat): every agent's mean place, and the
test seat's profile against our tournament profile: place (tournament ~7 of 16, last 4-8 weekly runs 6.8-7.0), seal
turn (staff games ~300-330), region at the seal over a fair share (~.62), gain before the seal from rivals still open
(.10; conversion analysis), dead before sealing. Games converted with cnn2/arena_convert.py (arrays + death check).
usage: field_profile.py GAMES_DIR [GAMES_DIR ...]   (converts into GAMES_DIR/../rootcnn_<name>)"""
import collections, glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/lab-iacd-data/cnn2"))
from value_data import futures

TOURN = dict(place="6.8-7.0", seal_turn="300-330", seal_share=".62", gain_open=".10")
places = collections.defaultdict(list); prof = collections.defaultdict(list)
for d in sys.argv[1:]:
    files = sorted(glob.glob(d + "/seed_*.json"))
    conv = os.path.join(os.path.dirname(os.path.abspath(d)), "rootcnn_" + os.path.basename(os.path.abspath(d)))
    subprocess.run([sys.executable, os.path.expanduser("~/lab-iacd-data/cnn2/arena_convert.py"), conv] + files,
                   check=True, stdout=subprocess.DEVNULL)
    meta = json.load(open(conv + "/meta.json"))
    for f in files:
        g = json.load(open(f)); test = g["session"]["test_seat"]
        for i, (name, r) in enumerate(zip(g["lineup"], g["results"][0])):
            places[name].append(r["rank"])
        gid = f"a{g['seeds'][0]}"
        if gid not in meta:
            continue
        z = np.load(f"{conv}/{gid}.npz")
        seal, share, dead = futures(z["heads"], z["heading"], z["alive"], z["laid"])
        prof["place"].append(g["results"][0][test]["rank"])
        prof["dead_unsealed"].append(float(dead[test]))
        if seal[test] >= 0:
            prof["seal_turn"].append(int(seal[test])); prof["seal_share"].append(float(min(share[test], 1.5)))
try:
    import field_seats as S
    team = S.NAMED
except Exception:
    S, team = None, {}
print("mean place per seat (field + test seat), target = the team's tournament mean place (21 Nov - 1 Dec):")
for name, v in sorted(places.items(), key=lambda kv: np.mean(kv[1])):
    t = team.get(name); tgt = f"target {S.TARGET[t]:5.2f} ({t}, {S.TEAMS[t][0]} {S.TEAMS[t][1]})" if t else ""
    print(f"  {name:44s} n {len(v):3d}  place {np.mean(v):5.2f} +- {1.96 * np.std(v) / max(1, len(v)) ** .5:.2f}  {tgt}")
print("test seat profile vs tournament:")
for k, v in prof.items():
    v = np.array(v, float)
    print(f"  {k:14s} {v.mean():7.3f} +- {1.96 * v.std() / max(1, len(v)) ** .5:.3f} (n {len(v)})   tournament {TOURN.get(k, '-')}")
