"""The cut and race labels inside train.py: targets, the losses, the net's heads (pytest test_train.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from test_labels import big_room, loop_inwards, walk  # noqa: E402

LN2 = float(np.log(2))


def sample(t=5):
    """Rider 0 loops around a 5 x 5 square and steps inside (closed at turn 15, inside at 16); rider 1 stands still
    far away and is dead from turn 16. Everything is rider 0's territory."""
    ring = [tuple(map(int, rc)) for rc in loop_inwards()[1][:, 0]]
    laid, heads = walk(T.N, [ring, [(60, 60)]])
    alive = np.ones((len(heads), 2), np.bool_)
    alive[16, 1] = False
    owner = np.zeros((T.N, T.N), np.int8)
    trail = np.where((laid >= 0) & (laid <= t), 0, -1).astype(np.int8)
    trail[60, 60] = 1
    return dict(t=t, owner=owner, trail=trail, heads=heads[t], heading=np.zeros(2, np.int64), alive=alive[t],
                target=np.zeros((len(T.HORIZONS), T.N, T.N), np.int8), game=(laid, heads, alive))


def test_cut_targets_follow_the_game():
    assert T.CUT_K == (10, 30, 100)
    tgt, valid = T.cut_targets([sample()])
    assert tgt.shape == (1, 2, T.CC, T.N, T.N) and valid.shape == (1, 2, 3)
    # 10 turns on (turn 15) the ring is closed but its head still touches both sides: nothing lost yet
    assert tgt[0, 0, 0].sum() == 0 and tgt[0, 0, 1].sum() == 0
    # 30 and 100 turns on is the game's last turn (16): inside, the rider has lost all of the outside
    free_outside = T.N * T.N - 16 - 9 - 1                   # less the ring, its inside and rider 1's cell
    for j in (1, 2):
        assert tgt[0, 0, 2 * j].sum() == free_outside and tgt[0, 0, 2 * j + 1].sum() == 8
        assert tgt[0, 0, 2 * j, 4, 4] == 0 and tgt[0, 0, 2 * j, 0, 0] == 1 and tgt[0, 0, 2 * j + 1, 6, 4] == 1
    assert valid[0].tolist() == [[True, True, True], [True, True, True]]        # rider 1, dead at turn 16, as at turn 15
    assert tgt[0, 1].sum() == 0                             # none of the board is rider 1's territory


def test_cut_loss_counts_only_labelled_riders():
    tgt, valid = T.cut_targets([sample()])
    zero = torch.zeros(1, 2, T.CC, T.N, T.N)
    assert T.cut_loss(zero, tgt, valid).item() == pytest.approx(2 * LN2, rel=1e-5)
    right = (tgt * 2 - 1) * 30
    assert T.cut_loss(right, tgt, valid).item() < 1e-6
    wrong = right.clone()
    wrong[0, 1, 2:] = 30
    valid[0, 1, 1:] = False                                 # as if rider 1 had no label 30 and 100 turns on: ignored
    assert T.cut_loss(wrong, tgt, valid).item() < 1e-6
    wrong[0, 1, 0] = 30                                     # it has one 10 turns on: counted
    assert T.cut_loss(wrong, tgt, valid).item() > 1
    assert T.cut_loss(zero, tgt, torch.zeros_like(valid)).item() == 0
    dead = dict(sample(), alive=np.array([True, False]))    # a rider dead now has no label at all
    assert T.cut_targets([dead])[1][0].tolist() == [[True] * 3, [False] * 3]


def test_cut_weight_counts_the_rare_cells_more(monkeypatch):
    tgt, valid = T.cut_targets([sample()])
    missed = torch.full_like(tgt, -30.0)                    # says no cell is lost or on a line
    false = (tgt * 2 - 1) * 30
    false[0, 0, 0, 100, 100] = 30                           # one false alarm, everything else right
    plain = T.cut_loss(missed, tgt, valid).item(), T.cut_loss(false, tgt, valid).item()
    monkeypatch.setattr(T, "CUT_WEIGHT", 5.0)
    assert T.cut_loss(missed, tgt, valid).item() == pytest.approx(5 * plain[0], rel=1e-5)
    assert T.cut_loss(false, tgt, valid).item() == pytest.approx(plain[1], rel=1e-5)
    assert plain[0] > 0 and plain[1] > 0


def test_batches_built_ahead_are_the_ones_built_in_place(monkeypatch):
    for name in ("STRUCT", "CUT", "RACE"):
        monkeypatch.setattr(T, name, 1.0)
    samples = [sample(5), dict(rooms(), game=sample()["game"]), sample(3), sample(7), sample(9)]
    order = np.array([3, 0, 4, 1, 2])
    batches = T.Batches(samples, order, 2, T.N)
    assert len(batches) == 3
    here = [T.prepare([samples[j] for j in order[i:i + 2]], T.N, labels=True) for i in (0, 2, 4)]
    assert all(t is not None for t in here[0]) and here[2][0].shape[0] == 1
    populations = 0
    for workers in (0, 2):
        got = list(T.ahead(batches, workers))
        assert len(got) == 3
        assert T.loss_of(T.Forecast(T.N, 8), got[0], T.N)[0].item() > 0      # taken as prepared, not as samples
        for a, b in zip(got, here):
            assert len(a) == len(b) == 9
            for u, v in zip(a, b):
                assert torch.equal(u, v)
                populations += 1
    assert populations == 2 * 3 * 9
    torch.manual_seed(0)
    model = T.Forecast(T.N, 8)
    direct = T.loss_of(model, [samples[j] for j in order[:2]], T.N, labels=True)[0]
    assert T.loss_of(model, here[0], T.N)[0].item() == direct.item()
    assert T.loss_of(model, [samples[j] for j in order[:2]], T.N)[0].item() < direct.item()    # ownership alone


def test_the_yes_no_heads_start_at_their_frequency(monkeypatch):
    for name in ("STRUCT", "CUT", "RACE"):
        monkeypatch.setattr(T, name, 1.0)
    samples = [sample(5), dict(rooms(), t=0, game=sample()["game"]), sample(9)]
    model = T.Forecast(T.N, 8)
    x, xn, base, tgt, alive, st, ct, valid, rt = T.prepare(samples, T.N, labels=True)
    before = model(x, xn, base, alive)
    half = T.cut_loss(model.cut, ct, valid).item()
    assert half == pytest.approx(2 * LN2, rel=1e-5)
    rates = T.start_at_base_rates(model, samples)
    # the frequencies are the targets' own, over labelled riders' cells
    v = valid.repeat_interleave(2, 2)[:, :, :, None, None].float()
    assert torch.allclose(rates["cuts"], ((ct * v).sum((0, 1, 3, 4)) / (v.sum((0, 1, 3, 4)) * T.N ** 2)).clamp(1e-6, 0.5))
    living = alive[:, :, None, None].float()
    assert rates["choke"].item() == pytest.approx(((rt[:, :, 0] * living).sum() / (living.sum() * T.N ** 2)).item(), rel=1e-5)
    assert (rates["cuts"] > 1e-6).sum() >= 2 and rates["choke"] > 1e-6        # some of each kind is there to count
    after = model(x, xn, base, alive)
    assert torch.equal(before, after)                       # the forecast is still today's territory
    assert torch.allclose(torch.sigmoid(model.cut[0, 0, :, 3, 3]), rates["cuts"], atol=1e-7)
    assert torch.sigmoid(model.race[0, 0, 0, 3, 3]).item() == pytest.approx(rates["choke"].item(), rel=1e-4)
    assert (model.race[:, :, 1:] == 0).all() and (model.struct == 0).all()   # the other outputs start where they did
    assert T.cut_loss(model.cut, ct, valid).item() < half / 2            # these toy positions lose far more than games do
    plain = T.Forecast(T.N, 8)
    monkeypatch.setattr(T, "CUT", 0.0)
    monkeypatch.setattr(T, "RACE", 0.0)
    assert T.start_at_base_rates(T.Forecast(T.N, 8), samples) == {}           # no such head, nothing to set
    assert plain is not None


def rooms():
    """test_labels.big_room on the full board: rider 0 at the entrance of room A, rider 1 in the wall beside A's
    bottom-right cell, nearer the corridor to the large room; every other cell is rider 0's trail."""
    small, head = big_room()
    trail = np.zeros((T.N, T.N), np.int8)
    trail[:16, :16] = np.where(small == 0, -1, 0)
    trail[5, 6] = 1
    return dict(t=0, owner=np.zeros((T.N, T.N), np.int8), trail=trail, heads=np.array([head, [5, 6]]),
                heading=np.zeros(2, np.int64), alive=np.ones(2, np.bool_),
                target=np.zeros((len(T.HORIZONS), T.N, T.N), np.int8))


def test_race_targets_name_the_chokes_and_who_is_first():
    tgt = T.race_targets([rooms(), dict(rooms(), alive=np.array([True, False]))])
    assert tgt.shape == (2, 2, T.RC, T.N, T.N)
    cells = lambda m: {tuple(map(int, rc)) for rc in np.argwhere(m.numpy())}                    # noqa: E731
    assert cells(tgt[0, 0, 0]) == {(2, 3), (5, 3), (6, 3), (7, 3)}
    assert cells(tgt[0, 0, 1]) == {(5, 3), (6, 3), (7, 3)}                  # rider 1 is a move nearer each
    assert cells(tgt[0, 1, 0]) == {(5, 5), (5, 3), (6, 3), (7, 3)} and cells(tgt[0, 1, 1]) == set()
    assert tgt[0, 0, 2, 5, 3] == pytest.approx(np.log2(1 + 3) / 8)          # rider 1's moves to A's cell above
    assert tgt[0, 0, 3, 5, 3] == pytest.approx(np.log2(1 + 4) / 8)          # rider 0's own
    # with rider 1 dead it has no labels and nobody races rider 0: the other's moves are 1 everywhere
    assert tgt[1, 1].sum() == 0 and cells(tgt[1, 0, 1]) == set() and (tgt[1, 0, 2] == 1).all()
    assert cells(tgt[1, 0, 0]) == {(2, 3), (5, 3), (6, 3), (7, 3)}


def test_race_loss_counts_choke_cells_of_living_riders():
    tgt = T.race_targets([rooms()])
    alive = torch.ones(1, 2, dtype=torch.bool)
    zero = torch.zeros(1, 2, T.RC, T.N, T.N)
    on = tgt[:, :, 0] > 0                                                   # 4 choke cells per rider
    moves = ((tgt[:, :, 2] ** 2 + tgt[:, :, 3] ** 2) * on).sum() / 8
    assert T.race_loss(zero, tgt, alive).item() == pytest.approx(2 * LN2 + moves.item(), rel=1e-5)
    right = tgt.clone()
    right[:, :, :2] = (tgt[:, :, :2] * 2 - 1) * 30
    assert T.race_loss(right, tgt, alive).item() < 1e-6
    off = right.clone()
    off[:, :, 1:] = torch.where(on[:, :, None], off[:, :, 1:], torch.full_like(off[:, :, 1:], 7.0))
    assert T.race_loss(off, tgt, alive).item() < 1e-6                       # only choke cells count for the last three
    off[0, 1] = 30
    assert T.race_loss(off, tgt, alive).item() > 1
    assert T.race_loss(off, tgt, torch.tensor([[True, False]])).item() < 1e-6


@pytest.mark.parametrize("struct,cut,race", [(s, c, r) for s in (0, 1) for c in (0, 1) for r in (0, 1)])
def test_the_net_carries_the_heads_it_was_trained_with(monkeypatch, struct, cut, race):
    monkeypatch.setattr(T, "STRUCT", float(struct))
    monkeypatch.setattr(T, "CUT", float(cut))
    monkeypatch.setattr(T, "RACE", float(race))
    torch.manual_seed(0)
    model = T.Forecast(T.N, 8)
    torch.nn.init.normal_(model.rider.head.weight)          # channels told apart
    batch = [sample()]
    x, xn, base, _, alive = T.batch_tensors(batch, T.N)
    out = model(x, xn, base, alive)
    assert out.shape == (1, 3, len(T.HORIZONS), T.N, T.N)
    assert [m is None for m in (model.struct, model.cut, model.race)] == [not struct, not cut, not race]
    raw = model.rider(T.with_totals(x, alive).flatten(0, 1))
    H = len(T.HORIZONS)
    assert raw.shape[1] == H + struct * T.SC + cut * T.CC + race * T.RC
    if struct:
        assert torch.equal(model.struct[0], raw[:, H:H + T.SC])
    if cut:
        assert torch.equal(model.cut[0], raw[:, H + struct * T.SC:H + struct * T.SC + T.CC])
    if race:
        assert torch.equal(model.race[0], raw[:, -T.RC:])
    state = model.state_dict()
    for name in ("STRUCT", "CUT", "RACE"):
        monkeypatch.setattr(T, name, 5.0)
    T.heads_of(state)
    assert (T.STRUCT, T.CUT, T.RACE) == (float(struct), float(cut), float(race))
    T.Forecast(T.N, 8).load_state_dict(state)
    if not (cut or race):                                   # a net saved before the heads were stored with it
        del state["labels"]
        for name in ("STRUCT", "CUT", "RACE"):
            monkeypatch.setattr(T, name, 5.0)
        T.heads_of(state)
        assert (T.STRUCT, T.CUT, T.RACE) == (float(struct), 0.0, 0.0)
        T.Forecast(T.N, 8).load_state_dict(state)
    elif (struct, cut, race) != (0, 0, 1):                  # the race head alone has as many channels as structure
        del state["labels"]
        with pytest.raises(AssertionError):                 # its channels would not say which heads they are
            T.heads_of(state)


@pytest.mark.parametrize("struct,race", [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0), (1.0, 2.0)])
def test_training_loss_adds_the_label_terms(monkeypatch, struct, race):
    monkeypatch.setattr(T, "STRUCT", struct)
    monkeypatch.setattr(T, "CUT", 0.5)
    monkeypatch.setattr(T, "RACE", race)
    model = T.Forecast(T.N, 8)                              # heads start at zero: the cut term is 2 ln 2
    batch = [sample(), sample(t=10)]
    plain = T.loss_of(model, batch, T.N)[0].item()
    alive = torch.from_numpy(np.stack([b["alive"] for b in batch]))
    doors = T.struct_loss(torch.zeros(2, 2, T.SC, T.N, T.N), T.struct_targets(batch), alive).item() if struct else 0
    chokes = T.race_loss(torch.zeros(2, 2, T.RC, T.N, T.N), T.race_targets(batch), alive).item() if race else 0
    np.random.seed(1)
    with_labels = T.loss_of(model, batch, T.N, aug=True, labels=True)[0].item()
    assert with_labels == pytest.approx(plain + struct * doors + 0.5 * 2 * LN2 + race * chokes, rel=1e-4)


@pytest.mark.parametrize("argv,seed", [([], 0), (["--seed", "7"], 7)])
def test_a_run_draws_from_the_seed_it_is_given(monkeypatch, tmp_path, argv, seed):
    class Reached(Exception):
        pass

    def stop(value):
        raise Reached(value)
    for name in ("DEVICE", "TOTALS", "COUNT_LOSS", "STRUCT", "CUT", "RACE", "CUT_WEIGHT"):
        monkeypatch.setattr(T, name, getattr(T, name))      # main() sets them: put back afterwards
    monkeypatch.setattr(T, "seeded", stop, raising=False)
    monkeypatch.setattr("sys.argv", ["train.py", str(tmp_path), "--res", "128", "--out", str(tmp_path / "run"),
                                     "--threads", str(torch.get_num_threads()), *argv])
    with pytest.raises(Reached) as reached:
        T.main()
    assert reached.value.args == (seed,)


def test_every_check_keeps_its_weights_and_the_best_stays_the_model(tmp_path):
    states = [{"w": torch.tensor([float(i)])} for i in range(3)]
    best, bad = T.checked(tmp_path, 10, states[0], 0.90, 1.00, 0)
    assert (best, bad) == (0.90, 0)
    best, bad = T.checked(tmp_path, 20, states[1], 0.95, best, bad)            # worse: kept, but not the model
    assert (best, bad) == (0.90, 1)
    best, bad = T.checked(tmp_path, 30, states[2], 0.89995, best, bad)         # better by under 1e-4: not a new best
    assert (best, bad) == (0.90, 2)
    assert sorted(p.name for p in (tmp_path / "checks").iterdir()) == ["step_10.pt", "step_20.pt", "step_30.pt"]
    assert [torch.load(tmp_path / "checks" / f"step_{s}.pt")["w"].item() for s in (10, 20, 30)] == [0.0, 1.0, 2.0]
    assert torch.load(tmp_path / "model.pt")["w"].item() == 0.0


def test_a_run_ends_at_its_cap_its_patience_or_its_stop_file(tmp_path):
    assert not T.over(tmp_path, elapsed=59, minutes=1, bad=2, patience=3)
    assert T.over(tmp_path, elapsed=61, minutes=1, bad=0, patience=3)
    assert T.over(tmp_path, elapsed=0, minutes=1, bad=3, patience=3)
    assert not T.over(tmp_path, elapsed=0, minutes=1, bad=50, patience=0)      # 0: bad checks never end the run
    (tmp_path / "STOP").touch()
    assert T.over(tmp_path, elapsed=0, minutes=1, bad=0, patience=0)
