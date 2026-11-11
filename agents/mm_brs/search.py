"""agents/mm_brs: Best-Reply Search (BRS) built over mm_ordering.

Instead of expanding all joint moves of all living opponents (3^k combinations), BRS models
the opponent phase by picking ONLY the single most dangerous opponent (the closest one) and
letting them play their best reply while assuming others stay on course or are ignored in that step.

It keeps the move ordering (best_moves) from mm_ordering and the endgame fill from mm_fill.
"""

import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.optimized.fill import nb_fill_move, nb_isolated

best_moves = {}    # path from root -> index of best move found for current iterative deepening search


def policy(board, heads, heading, alive, me, u):
    # 1. Região isolada: passa a usar o solver de enchimento de imediato
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))

    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)

    # Identificar adversários no jogo
    team = nearest_opponents(heads, alive, me, n, base.OPPONENTS)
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
    """Nó MIN (Best-Reply): seleciona apenas o adversário vivo mais próximo (mais perigoso)
    e itera apenas sobre as 3 jogadas desse adversário em vez de 3^k combinações.
    """
    alive = state[3]
    living_opponents = [i for i in range(1, len(alive)) if alive[i]]
    
    if not living_opponents:
        # Nenhum adversário no grupo direto: simula o avanço simples
        moves = [my_move] + [0] * (len(alive) - 1)
        return max_value(base.result(state, moves), depth - 1, alpha, beta, path + (0,))

    # Selecionar o adversário mais próximo (Best-Reply target)
    heads = state[1]
    n = state[0].shape[0]
    target_opp = None
    min_dist = np.inf

    my_head = heads[0]
    for opp_idx in living_opponents:
        opp_head = heads[opp_idx]
        dr = abs(int(opp_head[0]) - int(my_head[0]))
        dc = abs(int(opp_head[1]) - int(my_head[1]))
        dist = min(dr, n - dr) + min(dc, n - dc)
        if dist < min_dist:
            min_dist = dist
            target_opp = opp_idx

    # Apenas 3 opções de movimento para o adversário alvo (os outros avançam 'forward' = 0)
    value, best = np.inf, None
    for opp_move in first(3, path):
        moves = [0] * len(alive)
        moves[0] = my_move
        moves[target_opp] = opp_move  # Best-Reply do adversário mais perigoso
        
        v = max_value(base.result(state, moves), depth - 1, alpha, beta, path + (opp_move,))
        if v < value:
            value, best = v, opp_move
        if value <= alpha:
            break                 # Poda Alfa
        beta = min(beta, value)

    best_moves[path] = best
    return value