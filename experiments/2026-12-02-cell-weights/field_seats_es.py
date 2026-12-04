"""The realistic field (1 Dec, Tiago: the tournament has no clones; measure with ONE seat of the agent under test among
15 distinct, competitive opponents, each at the same fraction of its real budget). Import this module before the game:
it sets every minimax clock to FIELD_FRACTION of the 1.5 s limit (fixed clocks 1.4 s x f, the adaptive clock's limit
1.5 s x f), and the MCTS seats pin their iterations at sharp's measured tournament budget (budget_sharp_total.json) x f x
their measured cost share, as the stack matches did.

Seats (module:attribute names for tron.evaluate):
  field_seats:deployed     the submitted agent (sharp)                     - the test seat in the calibration
  field_seats:life         sharp, life leaf                                (cost share .636)
  field_seats:guided_old   sharp + CNN steer, deployed trail CNN (GPU)    (.937)
  field_seats:guided_new   sharp + CNN steer, trail_r18_25 (GPU)          (.937)
  field_seats:rw75         sharp, territory leaf rank weight .75          (1.0)
  field_seats:taught       sharp with the blunder-taught MLP (teach_pun)  (1.0)
FIELD = the 15 distinct minimax agents (teammates'), never an agent under test: a test variant that were also an opponent
would face its own copy and change the field between arms (1 Dec: the pairing check failed that way). The minimax clock
has its own fraction MM_FRACTION (default = FIELD_FRACTION): the knob that calibrates the field's strength until the
deployed agent's place and profile match the tournament's."""
import json, os, time
from pathlib import Path

F = float(os.environ.get("FIELD_FRACTION", "0.25"))                 # our MCTS seats' budget fraction
FM = float(os.environ.get("MM_FRACTION", os.environ.get("FIELD_FRACTION", "0.25")))   # the minimax field's clock fraction
LIMIT = 1.5

import agents.mm_paranoid_all.search as _base                 # brs, brs_fast, brs_sm, ordering, fill, mpmix(brs)
import agents.mm_paranoid.search as _paranoid
import agents.mm_iterative.search as _iterative
import agents.mm_table.clock as _clock                         # table, brs_table, maxn, offensive, mpmix(maxn/off)
import agents.mm_delay_loss.search as _delay
for m in (_base, _paranoid, _iterative, _delay):
    m.TIME_LIMIT = 1.4 * FM
_clock.LIMIT_S = LIMIT * FM

from agents.mcts import guided   # noqa: E402  (compiled, warmed, GPU started at import, never inside a move)
from agents.mcts import sharp    # noqa: E402
from agents.mcts import play as P  # noqa: E402

W = Path(sharp.__file__).resolve().parent / "weights"
MODEL = json.load(open(os.environ.get("FIELD_BUDGET", os.path.expanduser("~/lab-iacd-data/stack/budget_sharp_total.json"))))
TAUGHT = os.environ.get("FIELD_TAUGHT", os.path.expanduser("~/lab-iacd-data/opening_closed/teach_pun.npz"))
SEATS = {"deployed": ({}, False, 1.0), "life": ({"MCTS_LEAF": "life"}, False, 0.636),
         "guided_old": ({"MCTS_TRAIL_WEIGHTS": str(W / "trail_recent16.npz")}, True, 0.937),
         "guided_new": ({"MCTS_TRAIL_WEIGHTS": str(W / "trail_r18_25.npz")}, True, 0.937),
         "rw75": ({"MCTS_RANK_WEIGHT": "0.75"}, False, 1.0), "taught": ({"ROOT_PRIOR": TAUGHT}, False, 1.0),
         # the evolved cell weights (field_es/es_driver.py; agents.mcts.cell_weights on main_tree_es): MCTS_CELL_THETA
         # comes from the driver per game; 0.44 = its iterations against the territory leaf at equal time (measured)
         "weighted": ({"MCTS_LEAF": "weighted"}, False, 0.44)}
_models = {}


def _model(name, share):
    path = os.environ.get("FIELD_TMP", "/tmp") + f"/field_budget_{os.getpid()}_{name}.json"
    if name not in _models:
        m = dict(MODEL, scale=MODEL.get("scale", 1.0) * F * share)
        json.dump(m, open(path, "w")); _models[name] = path
    return _models[name]


def _seat(name):
    extra, cnn, share = SEATS[name]

    def play(board, position, opponent_heads):
        env = {"MCTS_LEAF": "territory", "MCTS_RANK_WEIGHT": "0.5", "ROOT_PRIOR": str(sharp.WEIGHTS),
               "MCTS_TRAIL_WEIGHTS": str(W / "trail_recent16.npz"), "MCTS_BUDGET_MODEL": _model(name, share), **extra}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return (guided.play if cnn else sharp.play)(board, position, opponent_heads)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return play


deployed, life, guided_old, guided_new, rw75, taught, weighted = (_seat(n) for n in SEATS)
FIELD = [f"agents.{a}.play:play" for a in ("mm_alphabeta", "mm_brs", "mm_brs_fast", "mm_brs_sm", "mm_brs_table",
                                            "mm_delay_loss", "mm_fill", "mm_iterative", "mm_maxn", "mm_mpmix", "mm_offensive",
                                            "mm_ordering", "mm_paranoid", "mm_paranoid_all", "mm_table")]
assert len(set(FIELD)) == 15


# Calibration round 1 (8 games): mm_fill / mm_ordering at 0.05 s placed 5.4 / 6.8 vs TronAI / AAA's 9.8 / 9.7 -> 0.01 s.
# FIELD3 (1 Dec, calibration round 2 at 19 games): Encurralados -> voronoi_greedy (what they play), tron-labs 0.3 s,
# AAA/TronAI -> greedy_space (too strong; both changed agents), aarv/por-definir -> voronoi_greedy (clones too weak).
# THE NAMED FIELD (1 Dec, Tiago: name the seats after the teams and match the tournament's spread). Each seat stands in
# for one team: an agent of that team's time type (transcripts 21 Nov - 1 Dec: per-move ms) at a clock set for its own
# call only (modules share clocks; seats move one at a time), calibrated toward the team's mean place in the same
# period (TARGET). Strength first, time type second: our heuristics are likely weaker than theirs. MotoGPt: we cannot
# copy the top team; its stand-in is the deployed MCTS at the FULL budget (stronger than a 1/4-budget test seat).
import importlib  # noqa: E402

TARGET = {"MotoGPt": 5.44, "MCP": 5.94, "Encurralados": 6.32, "ihavenomouthbutimustscream": 6.88, "aarv_the_legacy": 7.09,
          "carreta-furacao-ai": 7.89, "por-definir-ia": 8.20, "tron-labs": 8.21, "TronGame": 8.40, "Tronyaty": 9.21,
          "AAA": 9.74, "TronAI": 9.77, "overfit_squad": 10.46, "expired_licence": 10.75, "PIN": 12.02}
TEAMS = {"MotoGPt": ("mcts", 1.0), "MCP": ("mm_brs_table", 0.7), "Encurralados": ("voronoi_greedy", None),
         "ihavenomouthbutimustscream": ("mm_table", 1.0), "aarv_the_legacy": ("voronoi_greedy", None),
         "carreta-furacao-ai": ("mm_maxn", 0.5), "por-definir-ia": ("greedy_space", None), "tron-labs": ("mm_paranoid_all", 0.3),
         "TronGame": ("mm_brs_fast", 0.05), "Tronyaty": ("mm_alphabeta", None), "AAA": ("greedy_space", None),
         "TronAI": ("greedy_space", None), "overfit_squad": ("mm_iterative", 0.6), "expired_licence": ("minimax", None),
         "PIN": ("safe_random", None)}
_CLOCKED = (_base, _paranoid, _iterative, _delay)


def _team(team):
    agent, arg = TEAMS[team]
    if agent == "mcts":                                        # the deployed agent at budget fraction `arg`
        path = os.environ.get("FIELD_TMP", "/tmp") + f"/field_budget_{os.getpid()}_team_{team}.json"
        json.dump(dict(MODEL, scale=MODEL.get("scale", 1.0) * arg), open(path, "w"))
        env = {"MCTS_LEAF": "territory", "MCTS_RANK_WEIGHT": "0.5", "ROOT_PRIOR": str(sharp.WEIGHTS), "MCTS_BUDGET_MODEL": path}

        def play(board, position, opponent_heads):
            saved = {k: os.environ.get(k) for k in env}; os.environ.update(env)
            try:
                return sharp.play(board, position, opponent_heads)
            finally:
                for k, v in saved.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return play
    fn = importlib.import_module(f"agents.{agent}.play").play
    if arg is None:
        return fn

    def play(board, position, opponent_heads):
        saved = [m.TIME_LIMIT for m in _CLOCKED], _clock.LIMIT_S
        for m in _CLOCKED:
            m.TIME_LIMIT = arg
        _clock.LIMIT_S = arg + _clock.RESERVE_S                 # the adaptive clock's deadline ~ arg
        try:
            return fn(board, position, opponent_heads)
        finally:
            for m, v in zip(_CLOCKED, saved[0]):
                m.TIME_LIMIT = v
            _clock.LIMIT_S = saved[1]
    return play


def _attr(team):
    return "team_" + "".join(ch if ch.isalnum() else "_" for ch in team)


# OPPONENT RANDOMISATION (2 Dec, Tiago: the outcome depends on what the opponents play; learn against a family of
# them, not one fixed set): ES_OPP_SEED (the evolution driver sets it per pair, the same for both games of a pair)
# scales every stand-in's time by a factor in [0.5, 2] (fractions of our budget capped at 1, seconds at 1.4) and moves
# the voronoi stand-ins' mix by up to +-0.2 (VG_MIX, below).
import numpy as np  # noqa: E402
_OPP = np.random.default_rng(int(os.environ["ES_OPP_SEED"])) if os.environ.get("ES_OPP_SEED") else None
if _OPP is not None:
    for _t, (_a, _arg) in list(TEAMS.items()):
        if isinstance(_arg, float):
            TEAMS[_t] = (_a, min(1.0 if _a == "mcts" else 1.4, _arg * float(np.exp(_OPP.uniform(np.log(0.5), np.log(2.0))))))
for _t in TEAMS:
    globals()[_attr(_t)] = _team(_t)
NAMED = {f"field_seats:{_attr(t)}": t for t in TEAMS}
if os.environ.get("FIELD_KIND", "named") == "named":
    FIELD = list(NAMED)
assert len(set(FIELD)) == 15


# TEAM CLONES (1 Dec, Tiago: a network that plays the move directly, no search): the frozen trail trunk (trail_cnn,
# the deployed weights) + a team's policy head (cnn2/team_train.py), from the inputs the training built
# (trail_cnn.inputs over nb_voronoi_owner). play() does not say whose trail a cell is: the seat records its own path from
# the game's first move (channel 5 is the rider's own trail; the others' owners are not read by the rider's channels).
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
import sys as _sys  # noqa: E402
_sys.path.insert(0, os.path.expanduser("~/lab-iacd-data/cnn2"))
from agents.mcts import trail_cnn as _C  # noqa: E402
from tron.optimized.features import nb_voronoi_owner  # noqa: E402
from heada_train_head import Head  # noqa: E402
_DIRS = ("north", "east", "south", "west")
CLONES = os.path.expanduser("~/lab-iacd-data/cnn2")


class Clone:
    def __init__(self, team, P=9):
        self.P, self.dev = P, _C.device()
        self.head = Head(p=P); z = np.load(f"{CLONES}/team_{team}.npz")
        self.head.load_state_dict({k: torch.as_tensor(z[k]) for k in self.head.state_dict()}); self.head.to(self.dev).eval()
        self.trail, self.filled = set(), None

    def inputs(self, board, position, opponent_heads):
        """The rider's (11, n, n) input as the training built it, and (heads, heading)."""
        b = np.asarray(board, np.uint8); n = b.shape[0]; filled = int(b.sum())
        if self.filled is None or filled < self.filled or filled <= len(opponent_heads) + 1:
            self.trail = set()                                   # a new game
        self.filled = filled
        riders = [position] + list(opponent_heads)
        heads = np.array([[r, c] for r, c, _ in riders], np.int32)
        heading = np.array([_DIRS.index(d) for _, _, d in riders], np.int8)
        alive = np.ones(len(riders), np.bool_)
        self.trail.add((int(heads[0, 0]), int(heads[0, 1])))
        trail = np.full((n, n), -1, np.int8)
        for r, c in self.trail:
            trail[r, c] = 0
        owner = np.asarray(nb_voronoi_owner(b, heads, alive))
        return _C.inputs(owner, trail, b != 0, heads, heading, alive)[0], heads, heading

    @torch.inference_mode()
    def __call__(self, board, position, opponent_heads, _x=None):
        x, heads, heading = _x if _x is not None else self.inputs(board, position, opponent_heads)
        W = _C._load(self.dev); h = torch.from_numpy(x[None]).to(self.dev)
        h = TF.relu(TF.conv2d(TF.pad(h, (1, 1, 1, 1), mode="circular"), W["stem/weight"], W["stem/bias"]))
        for k, d in enumerate(_C.DILATIONS):
            h = h + TF.relu(TF.conv2d(TF.pad(h, (d, d, d, d), mode="circular"), W[f"layers/{k}/weight"], W[f"layers/{k}/bias"], dilation=d))
        h = h[0].float().cpu().numpy(); n, half = h.shape[-1], self.P // 2
        r, c = int(heads[0, 0]), int(heads[0, 1])
        rr, cc = np.arange(r - half, r + half + 1) % n, np.arange(c - half, c + half + 1) % n
        p = np.ascontiguousarray(np.rot90(h[:, rr[:, None], cc[None, :]], k=int(heading[0]), axes=(-2, -1)))
        logits = self.head(torch.from_numpy(p[None]).to(self.dev)).cpu().numpy()[0]
        b = np.asarray(board) != 0; DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)
        legal = [not b[(r + DR[(heading[0] + s) % 4]) % n, (c + DC[(heading[0] + s) % 4]) % n] for s in (0, -1, 1)]
        move = int(np.argmax(np.where(legal, logits, -1e9))) if any(legal) else 0
        return ("forward", "left", "right")[move]


for _t in ("aarv_the_legacy", "por-definir-ia", "Tronyaty"):
    if os.path.exists(f"{CLONES}/team_{_t}.npz"):
        TEAMS[_t] = ("clone", None)
        globals()[_attr(_t)] = Clone(_t)


# HYBRID STAND-INS (1 Dec, Tiago: mix our heuristics with the team networks; their agents likely have phases). The best
# imitator of each team per phase on the test days (cnn2/phase_agree.py): open 0-50 / 50-200 / 200+ (by the seat's own
# move count) and sealed (its region closed off, nb_isolated). "clone" = the team's network (Clone).
from tron.optimized.fill import nb_isolated as _isolated  # noqa: E402
PHASES = ("open 0-50", "open 50-200", "open 200+", "sealed")
HYBRID = {"Tronyaty": ("vg_mix",) * 3 + ("voronoi_greedy",),                     # was pure voronoi (1.000): see VG_MIX
          "Encurralados": ("vg_mix",) * 3 + ("voronoi_greedy",),
          "aarv_the_legacy": ("vg_mix",) * 3 + ("voronoi_greedy",),           # clone alone placed 11.4 vs 7.1; pure voronoi
          "por-definir-ia": ("vg_mix",) * 3 + ("voronoi_greedy",),            # overstated their predictability (see VG_MIX)
          "expired_licence": ("greedy_space", "greedy_space", "greedy_space", "voronoi_greedy"),
          "PIN": ("greedy_space", "greedy_space", "voronoi_greedy", "greedy_space")}


# VG_MIX (1 Dec, Tiago: test the exploit where the field is as predictable as the tournament): pure voronoi_greedy for
# aarv / por-definir made 4 of 15 seats fully predictable, but their real voronoi agreement on informative moves is ~.45
# / ~.6 (cnn2 mixture_eval, 1 Dec; REAL_VG below). Each move such a seat plays voronoi_greedy with probability VG_MIX, else its clone.
VG_MIX = {"aarv_the_legacy": 0.3, "por-definir-ia": 0.5,        # 0.4 / 0.5 measured .50 / .69 (3 games); .35 gave .39 (6)
          # Tiago: pure voronoi stand-ins agree 100% and inflate the exploit. Real agreement by distance to the nearest
          # head (<=5 / 6-15 / >15): Tronyaty .98/.95/.91, Encurralados .98/.82/.79: p per distance bucket.
          "Tronyaty": (0.98, 0.9, 0.85), "Encurralados": (0.98, 0.8, 0.75)}   # (.95,.85,.75)/(.95,.55,.45) gave .88/.59
VG_MIX_SEED = 20261201
if _OPP is not None:                                                     # OPPONENT RANDOMISATION (above)
    VG_MIX = {_t: (tuple(float(np.clip(x + _OPP.uniform(-0.15, 0.15), 0, 1)) for x in _v) if isinstance(_v, tuple)
                   else float(np.clip(_v + _OPP.uniform(-0.2, 0.2), 0, 1))) for _t, _v in VG_MIX.items()}
REAL_VG = {"aarv_the_legacy": 0.45, "por-definir-ia": 0.60, "Tronyaty": 0.925, "Encurralados": 0.80}   # n-weighted over distance


class Hybrid:
    def __init__(self, team):
        self.team, self.turn, self.filled = team, 0, None
        self.clone = Clone(team) if {"clone", "vg_mix"} & set(HYBRID[team]) else None
        names = (set(HYBRID[team]) - {"clone", "vg_mix"}) | ({"voronoi_greedy"} if "vg_mix" in HYBRID[team] else set())
        self.fns = {a: importlib.import_module(f"agents.{a}.play").play for a in names}
        self.rng = np.random.default_rng(VG_MIX_SEED)

    def phase(self, board, position, opponent_heads):
        b = np.asarray(board, np.uint8); filled = int(b.sum())
        if self.filled is None or filled < self.filled or filled <= len(opponent_heads) + 1:
            self.turn = 0
        self.filled = filled; self.turn += 1
        riders = [position] + list(opponent_heads)
        h = np.array([[r, c] for r, c, _ in riders], np.int64); a = np.ones(len(riders), np.bool_)
        if _isolated(b, h, a, 0):
            return 3
        return 0 if self.turn <= 50 else (1 if self.turn <= 200 else 2)

    def __call__(self, board, position, opponent_heads):
        agent = HYBRID[self.team][self.phase(board, position, opponent_heads)]
        if self.clone is not None:
            x = self.clone.inputs(board, position, opponent_heads)        # keeps the clone's own-path record current
            if agent == "vg_mix":
                p = VG_MIX[self.team]
                if isinstance(p, tuple):                               # by distance to the nearest other head
                    n = np.asarray(board).shape[0]; r0, c0, _ = position
                    dmin = min((min(abs(r - r0), n - abs(r - r0)) + min(abs(c - c0), n - abs(c - c0)) for r, c, _ in opponent_heads), default=999)
                    p = p[0] if dmin <= 5 else (p[1] if dmin <= 15 else p[2])
                agent = "voronoi_greedy" if self.rng.random() < p else "clone"
            if agent == "clone":
                return self.clone(board, position, opponent_heads, _x=x)
        return self.fns[agent](board, position, opponent_heads)


for _t in HYBRID:
    if all(a != "clone" or os.path.exists(f"{CLONES}/team_{_t}.npz") for a in HYBRID[_t]):
        TEAMS[_t] = ("hybrid", None)
        globals()[_attr(_t)] = Hybrid(_t)


# FILL PROFILES (1 Dec, Tiago: most teams fill well, the weaker ones worse; a closed-in rider needs no imitation): each team
# seat carries its team's measured fill efficiencies (fill_profiles.json); the harness (main_tree_field tron/evaluate.py)
# moves a sealed rider with the solver and crashes it after the drawn fraction of its region. The test seat has none
# (our own fill = the solver's, measured .985 median in the tournament).
PROFILE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fill_profiles.json")))


class Profiled:
    def __init__(self, fn, values):
        self.fn, self.values = fn, np.asarray(values, float)

    def __call__(self, board, position, opponent_heads):
        return self.fn(board, position, opponent_heads)

    def fill_efficiency(self, rng):
        return float(rng.choice(self.values))


for _t in TEAMS:
    globals()[_attr(_t)] = Profiled(globals()[_attr(_t)], PROFILE[_t])


# THE EXPLOIT SEAT (1 Dec, Tiago: predicting the teams is the bigger gain; it must not cost us when they switch):
# the deployed agent, plus agents.mcts.exploit's Tracker: riders currently playing voronoi_greedy (6 consecutive
# informative agreements, dropped at the first disagreement) get its rollout as the search's steer maps; with nobody
# labelled no maps are passed (exactly the deployed agent's path). Its own time (tracking + rollouts) is charged:
# EXPLOIT_SHARE = its measured share of the deployed agent's iterations (default 1.0 until measured).
from agents.mcts import exploit as _X  # noqa: E402
EXPLOIT_SHARE = float(os.environ.get("EXPLOIT_SHARE", "1.0"))


class ExploitSeat:
    """soft (1 Dec, Tiago: don't drop a prediction on one miss; MCTS samples futures): _X.SoftTracker, the lean scaled by
    each rider's voronoi weight; hard: the first version (label after 6 informative agreements, dropped at a miss)."""
    def __init__(self, soft=True):
        self.soft = soft
        self.tracker = _X.SoftTracker() if soft else _X.Tracker(); self.stats = {"moves": 0, "labelled_moves": 0, "seconds": 0.0}

    def __call__(self, board, position, opponent_heads):
        t0 = time.perf_counter()
        labelled = self.tracker.observe(board, position, opponent_heads)
        steer = self.tracker.steer(board, position, opponent_heads, labelled) if labelled else None
        self.stats["moves"] += 1; self.stats["labelled_moves"] += steer is not None; self.stats["seconds"] += time.perf_counter() - t0
        env = {"MCTS_LEAF": "territory", "MCTS_RANK_WEIGHT": "0.5", "ROOT_PRIOR": str(sharp.WEIGHTS),
               "MCTS_BUDGET_MODEL": _model("exploit", EXPLOIT_SHARE)}
        saved = {k: os.environ.get(k) for k in env}; os.environ.update(env)
        try:
            k = sharp.k_at(sharp.turn_of(board, opponent_heads), sharp.K_OPEN, sharp.K_LATE)
            w = sharp.weights()
            return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(w, k), node_prior=w, shared=True,
                           steer_given=steer)
        finally:
            for k_, v in saved.items():
                os.environ.pop(k_, None) if v is None else os.environ.__setitem__(k_, v)


exploit = ExploitSeat(soft=True)
exploit_hard = ExploitSeat(soft=False)


# GENERALISATION POOLS (2 Dec, Tiago: the evolved weights must not overfit to the tournament's players; generalise to
# unseen opponents): ES_POOL=train draws each game's 15 opponents (no repeats: seats keep per-game state) from
# POOL_TRAIN; ES_POOL=heldout seats all of POOL_HELDOUT (agent families never in training) plus 6 drawn from POOL_TRAIN.
# Held out across strength (Tiago: holding out only the strongest trains against weak play): by the stand-ins' field
# places (calibration round 2) strong ihavenomouth (mm_table 6.0), middle carreta (mm_maxn 7.5) and TronGame
# (mm_brs_fast 8.7), weak overfit (mm_iterative 10.5) and expired (minimax 12.5); training keeps tron-labs, MCP and
# MotoGPt (5.4-5.9) and the rest.
HELD_FAMILIES = ("mm_table", "mm_maxn", "mm_brs_fast", "mm_iterative", "minimax")
HELD_TEAMS = ("ihavenomouthbutimustscream", "carreta-furacao-ai", "TronGame", "overfit_squad", "expired_licence")
POOL_TRAIN = ([f"agents.{a}.play:play" for a in ("mm_alphabeta", "mm_brs", "mm_brs_sm", "mm_brs_table", "mm_delay_loss",
                                                 "mm_fill", "mm_mpmix", "mm_offensive", "mm_ordering", "mm_paranoid",
                                                 "mm_paranoid_all", "voronoi_greedy", "greedy_space")]
              + [f"field_seats:{_attr(t)}" for t in TEAMS if t not in HELD_TEAMS])
POOL_HELDOUT = [f"agents.{a}.play:play" for a in HELD_FAMILIES] + [f"field_seats:{_attr(t)}" for t in HELD_TEAMS]
