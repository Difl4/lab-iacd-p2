"""Always forward: the weakest legal agent. Also the shape of an agent with no twins (a learned
model writes its own play(), loading weights at import)."""


def play(board, position, opponent_heads):
    return "forward"
