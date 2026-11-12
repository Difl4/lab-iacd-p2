"""agents/mm_brs: Best-Reply Search (BRS) built over mm_ordering.

Instead of expanding all joint moves of all living opponents (3^k combinations), BRS loops
over every living opponent individually, evaluates their 3 candidate moves while keeping
the remaining opponents executing an immediate safe move (BRS+), and picks the worst outcome
for us.

Inherits move ordering (best_moves) and endgame fill from mm_ordering.
"""

import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.optimized.fill import nb_fill_move, nb_isolated

best_moves = {}    # path from root -> index of the best move/branch found there


def policy(board, heads, heading, alive, me, u):
    # 1. Região isolada: desativa pesquisa e usa o solver de enchimento
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))

    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)

    # Inclui TODOS os adversários vivos, ordenados do mais próximo para o mais distante
    team = nearest_opponents(heads, alive, me, n, len(alive))
    if not team:
        return best

    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_), heads[others])

    best_moves.clear()
    for depth in range(1, base.MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except base.OutOfTime:
            break                 # Tempo esgotado: mantém a jogada da profundidade anterior completa
        best = move
        if abs(value) >= base.WIN:
            break                 # Vitória ou derrota garantida
    return best


def search(state, depth):
    """(best move, value) de um alpha-beta BRS a `depth` rondas de profundidade."""
    value = max_value(state, depth, -np.inf, np.inf, ())
    return best_moves.get((), 0), value


def first(count, path):
    """Ordenação de jogadas: testa primeiro o palpite guardado em `best_moves[path]`."""
    guess = best_moves.get(path)
    return range(count) if guess is None else [guess] + [i for i in range(count) if i != guess]


def max_value(state, depth, alpha, beta, path):
    """Nó MAX: a nossa vez (escolhe entre as nossas 3 jogadas relativas)."""
    alive = state[3]
    if depth == 0 or not alive[0] or not alive[1:].any():
        return base.evaluate(state, depth)

    value, best = -np.inf, None
    for move in first(3, path):
        v = min_value(state, depth, move, alpha, beta, path + (move,))
        if v > value:
            value, best = v, move
        if value >= beta:
            break                 # Poda Beta
        alpha = max(alpha, value)
    best_moves[path] = best
    return value


def min_value(state, depth, my_move, alpha, beta, path):
    """Nó MIN (Best-Reply Search com Ordenação e BRS+):
    Percorre TODOS os adversários vivos e avalia as suas 3 jogadas individuais,
    ordenando os ramos pelo histórico da profundidade anterior (`first`).
    Os adversários não ativos no ramo executam `first_safe_move` para evitar mortes falsas.
    """
    board, heads, heading, alive, _ = state

    # Pré-calcula a jogada segura imediata para cada adversário vivo
    default_moves = [0] * len(alive)
    default_moves[0] = my_move
    for i in range(1, len(alive)):
        if alive[i]:
            default_moves[i] = first_safe_move(board, heads, heading, i)

    living_opponents = [i for i in range(1, len(alive)) if alive[i]]
    num_branches = 3 * len(living_opponents)
    value, best = np.inf, None

    # Testa primeiro o ramo (adversário + jogada) guardado em best_moves[path]
    # Como `team` já vem ordenado por proximidade, na 1.ª profundidade avalia logo os mais próximos primeiro
    for branch in first(num_branches, path):
        opp_idx = living_opponents[branch // 3]
        opp_move = branch % 3

        moves = list(default_moves)
        moves[opp_idx] = opp_move

        v = max_value(base.result(state, moves), depth - 1, alpha, beta, path + (branch,))
        if v < value:
            value, best = v, branch
        if value <= alpha:
            break                 # Poda Alfa
        beta = min(beta, value)

    best_moves[path] = best
    return value