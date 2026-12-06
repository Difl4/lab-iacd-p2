"""Tournament entry point for mm_brs_sm (search.py and mm_brs_fast compile at import)."""

from tron.encoding import from_protocol, move_name

from .search import policy


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))


def play_table(board, position, opponent_heads):
    """The same search with MODE "table" (the opponents' replies weighted by the P(straight) table)."""
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0, "table")))


def play_net(board, position, opponent_heads):
    """The same search with MODE "net" (the opponents' replies weighted by agents/mm_brs_opp's opponent net)."""
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0, "net")))
