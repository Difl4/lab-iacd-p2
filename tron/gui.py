"""Tron light-cycles with a pygame window.

Run with `python -m tron.gui` (two human players by default). Each player is
either "human" or the name of a module that defines play(board, position,
opponent_heads), e.g. `python -m tron.gui human play` for a human against play.py.

Humans steer with four keys giving the wanted absolute heading; the game turns
it into the relative move of the rules. Pressing the reverse of the current
heading is ignored, because reversing is not a legal move.
"""

import argparse
import importlib
from collections import deque

import pygame

from tron.engine import TronGame, ask_agent, relative_move

CONTROLS = [
    ("WASD", {pygame.K_w: "north", pygame.K_d: "east", pygame.K_s: "south", pygame.K_a: "west"}),
    ("Arrows", {pygame.K_UP: "north", pygame.K_RIGHT: "east", pygame.K_DOWN: "south",
                pygame.K_LEFT: "west"}),
    ("IJKL", {pygame.K_i: "north", pygame.K_l: "east", pygame.K_k: "south", pygame.K_j: "west"}),
    ("Numpad", {pygame.K_KP8: "north", pygame.K_KP6: "east", pygame.K_KP5: "south",
                pygame.K_KP4: "west"}),
]
COLOURS = [(0, 220, 255), (255, 120, 0), (120, 255, 80), (255, 60, 200), (255, 230, 60),
           (160, 110, 255), (255, 80, 80), (80, 255, 200)]
BACKGROUND = (12, 14, 22)
GRID = (22, 25, 36)
TEXT = (230, 230, 230)
HEADER = 56
MAX_QUEUED = 3  # key presses remembered per human, one is used per turn


def dim(colour, factor=0.55):
    return tuple(int(c * factor) for c in colour)


def load_players(specs):
    """Return (name, play function or None for humans, keymap or None) per player."""
    players, keysets = [], iter(CONTROLS)
    for i, spec in enumerate(specs):
        if spec == "human":
            label, keymap = next(keysets)
            players.append((f"P{i + 1} {label}", None, keymap))
        else:
            players.append((f"P{i + 1} {spec}", importlib.import_module(spec).play, None))
    return players


class App:
    def __init__(self, args):
        self.args = args
        self.players = load_players(args.players)
        self.cell = args.cell
        self.width = args.size * self.cell
        pygame.init()
        pygame.display.set_caption("Tron")
        self.screen = pygame.display.set_mode((self.width, self.width + HEADER))
        self.font = pygame.font.SysFont("menlo,consolas,monospace", 16)
        self.big_font = pygame.font.SysFont("menlo,consolas,monospace", 28, bold=True)
        self.clock = pygame.time.Clock()
        self.seed = args.seed
        self.new_game()

    def new_game(self):
        self.game = TronGame(n_riders=len(self.players), size=self.args.size,
                             max_turns=self.args.max_turns, seed=self.seed,
                             names=[name for name, _, _ in self.players])
        if self.seed is not None:
            self.seed += 1  # a new, still reproducible, layout on restart
        self.queues = [deque(maxlen=MAX_QUEUED) for _ in self.players]
        self.started = False
        self.paused = False
        self.trails = pygame.Surface((self.width, self.width))
        self.trails.fill(BACKGROUND)
        if self.cell >= 4:
            for i in range(self.args.size):
                pygame.draw.line(self.trails, GRID, (i * self.cell, 0), (i * self.cell, self.width))
                pygame.draw.line(self.trails, GRID, (0, i * self.cell), (self.width, i * self.cell))
        for rider in self.game.riders:
            self.paint_cell(rider.row, rider.col, rider.index)

    def paint_cell(self, row, col, owner):
        rect = (col * self.cell, row * self.cell, self.cell, self.cell)
        pygame.draw.rect(self.trails, dim(COLOURS[owner % len(COLOURS)]), rect)

    def handle_key(self, key):
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_r:
            self.new_game()
        elif key == pygame.K_SPACE:
            if self.game.over:
                self.new_game()
            elif not self.started:
                self.started = True
            else:
                self.paused = not self.paused
        for index, (_, _, keymap) in enumerate(self.players):
            if keymap and key in keymap:
                self.queues[index].append(keymap[key])
                self.started = True
        return True

    def human_move(self, rider):
        queue = self.queues[rider.index]
        while queue:
            move = relative_move(rider.direction, queue.popleft())
            if move in ("left", "right"):
                return move  # same heading or reverse: try the next press
        return "forward"

    def tick(self):
        moves = {}
        for rider in self.game.alive:
            play = self.players[rider.index][1]
            moves[rider.index] = (self.human_move(rider) if play is None
                                  else ask_agent(play, self.game, rider.index)[0])
        self.game.step(moves)
        for index in moves:
            rider = self.game.riders[index]
            self.paint_cell(rider.row, rider.col, self.game.owner[rider.row, rider.col])

    def draw(self):
        self.screen.fill(BACKGROUND)
        self.screen.blit(self.trails, (0, HEADER))
        radius = max(self.cell, 4)
        for rider in self.game.riders:
            x = rider.col * self.cell + self.cell // 2
            y = rider.row * self.cell + self.cell // 2 + HEADER
            if rider.alive:
                pygame.draw.circle(self.screen, COLOURS[rider.index % len(COLOURS)], (x, y), radius)
                pygame.draw.circle(self.screen, TEXT, (x, y), radius, 1)
            else:
                pygame.draw.line(self.screen, TEXT, (x - radius, y - radius), (x + radius, y + radius), 2)
                pygame.draw.line(self.screen, TEXT, (x - radius, y + radius), (x + radius, y - radius), 2)
        self.draw_header()
        if not self.started:
            self.banner(["Press a direction key or SPACE",
                         "SPACE pause · R restart · ESC quit"])
        elif self.game.over:
            lines = ["Game over"]
            for rider, rank in self.game.ranking():
                status = "alive" if rider.alive else f"out on turn {rider.death_turn}"
                lines.append(f"#{rank:g}  {rider.name}  {status}")
            lines.append("SPACE or R to play again")
            self.banner(lines)
        elif self.paused:
            self.banner(["Paused"])
        pygame.display.flip()

    def draw_header(self):
        pygame.draw.rect(self.screen, (28, 31, 44), (0, 0, self.width, HEADER))
        turn_text = self.font.render(f"Turn {self.game.turn}/{self.game.max_turns}", True, TEXT)
        self.screen.blit(turn_text, (10, 8))
        x = 10
        for rider in self.game.riders:
            colour = COLOURS[rider.index % len(COLOURS)]
            surface = self.font.render(rider.name, True, colour if rider.alive else dim(colour, 0.35))
            self.screen.blit(surface, (x, 32))
            x += surface.get_width() + 20

    def banner(self, lines):
        surfaces = [self.big_font.render(lines[0], True, TEXT)]
        surfaces += [self.font.render(line, True, TEXT) for line in lines[1:]]
        height = sum(s.get_height() + 8 for s in surfaces) + 24
        width = max(s.get_width() for s in surfaces) + 48
        box = pygame.Surface((width, height), pygame.SRCALPHA)
        box.fill((0, 0, 0, 200))
        y = 12
        for surface in surfaces:
            box.blit(surface, ((width - surface.get_width()) // 2, y))
            y += surface.get_height() + 8
        area = self.screen.get_rect()
        self.screen.blit(box, ((area.width - width) // 2, (area.height - height) // 2))

    def run(self):
        running = True
        elapsed = 0.0
        while running:
            elapsed += self.clock.tick(120) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self.handle_key(event.key)
            if self.started and not self.paused and not self.game.over:
                while elapsed >= 1 / self.args.speed and not self.game.over:
                    elapsed -= 1 / self.args.speed
                    self.tick()
            else:
                elapsed = 0.0
            self.draw()
        pygame.quit()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Tron light-cycles.")
    parser.add_argument("players", nargs="*", default=["human", "human"],
                        help='"human" or a module with play(); default: human human')
    parser.add_argument("--size", type=int, default=128, help="board side in cells (default: 128)")
    parser.add_argument("--max-turns", type=int, default=2000, help="turn limit (default: 2000)")
    parser.add_argument("--speed", type=float, default=15, help="turns per second (default: 15)")
    parser.add_argument("--cell", type=int, default=6, help="cell size in pixels (default: 6)")
    parser.add_argument("--seed", type=int, default=None, help="seed for starting positions")
    args = parser.parse_args(argv)
    if len(args.players) < 2:
        parser.error("need at least two players")
    if args.players.count("human") > len(CONTROLS):
        parser.error(f"at most {len(CONTROLS)} human players")
    return args


def main(argv=None):
    App(parse_args(argv)).run()


if __name__ == "__main__":
    main()
