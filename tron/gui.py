"""Tron light-cycles with a pygame window.

Run with `python -m tron.gui` (two human players by default). Each player is
either "human" or the name of a module that defines play(board, position,
opponent_heads), e.g. `python -m tron.gui human play` for a human against play.py.

Every game is saved to --record-dir (default recordings/) as it ends, or when left midway, with its
seed and every move (tron/record.py). `python -m tron.gui --replay FILE` steps through a saved game:
LEFT/RIGHT one turn, UP/DOWN 10, PAGE UP/DOWN 100, HOME/END, SPACE play/pause; the legend shows each
rider's space (cells it reaches first). H hides or shows the text over the board, in both modes.

Humans steer with four keys giving the wanted absolute heading; the game turns
it into the relative move of the rules. Pressing the reverse of the current
heading is ignored, because reversing is not a legal move.
"""

import argparse
import importlib
import random
from collections import deque

import pygame

from tron import record as R
from tron.engine import ask_agent, relative_move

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
MARGIN = 80     # pixels left free around a board fitted to the screen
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


def fit_cell(size, screen):
    """The largest cell size, in pixels, that shows a size² board and the header on this screen."""
    width, height = screen
    return max(2, min((height - HEADER - MARGIN) // size, (width - MARGIN) // size))


class App:
    def __init__(self, args):
        self.args = args
        self.replaying = R.load(args.replay) if args.replay else None
        if self.replaying:
            self.players = [(f"P{i + 1} {p}", None, None) for i, p in enumerate(self.replaying["players"])]
            self.size = self.replaying["size"]
        else:
            self.players = load_players(args.players)
            self.size = args.size
        pygame.init()
        info = pygame.display.Info()
        self.cell = args.cell or fit_cell(self.size, (info.current_w, info.current_h))
        self.width = self.size * self.cell
        pygame.display.set_caption("Tron replay" if self.replaying else "Tron")
        self.screen = pygame.display.set_mode((self.width, self.width + HEADER))
        self.font = pygame.font.SysFont("menlo,consolas,monospace", 16)
        self.big_font = pygame.font.SysFont("menlo,consolas,monospace", 28, bold=True)
        self.clock = pygame.time.Clock()
        self.seed = args.seed if args.seed is not None else random.randrange(2 ** 31)   # always replayable
        self.overlay = True
        self.record = None
        self.space = None
        if self.replaying:
            self.show_turn(0)
        else:
            self.new_game()

    def new_game(self):
        self.save_record()
        self.record = R.new_record(self.args.players, self.size, self.args.max_turns, self.seed)
        self.game = R.replay(self.record)
        for rider, (name, _, _) in zip(self.game.riders, self.players):
            rider.name = name
        self.seed += 1  # a new, still reproducible, layout on restart
        self.queues = [deque(maxlen=MAX_QUEUED) for _ in self.players]
        self.started = False
        self.paused = False
        self.repaint()

    def save_record(self):
        """Write the game so far (finished or not) to --record-dir, once per turn count."""
        if self.record is None or not self.record["moves"] or self.args.no_record:
            return
        if self.record.get("_written") == len(self.record["moves"]):
            return
        R.finish(self.record, self.game)
        written = {k: v for k, v in self.record.items() if k != "_written"}
        R.save(written, self.args.record_dir)
        self.record["saved"] = written["saved"]
        self.record["_written"] = len(self.record["moves"])

    def show_turn(self, turn):
        """Replay mode: the saved game after `turn` turns."""
        last = len(self.replaying["moves"])
        turn = max(0, min(last, turn))
        if getattr(self, "game", None) is not None and turn == self.game.turn + 1:
            codes = self.replaying["moves"][self.game.turn]
            self.game.step({i: R.MOVES.get(c, c) for i, c in enumerate(codes) if c != R.DEAD})
        elif getattr(self, "game", None) is None or turn != self.game.turn:
            self.game = R.replay(self.replaying, turn)
        self.space = R.territories(self.game)
        self.started = True
        self.paused = True
        self.repaint()

    def repaint(self):
        self.trails = pygame.Surface((self.width, self.width))
        self.trails.fill(BACKGROUND)
        if self.cell >= 4:
            for i in range(self.size):
                pygame.draw.line(self.trails, GRID, (i * self.cell, 0), (i * self.cell, self.width))
                pygame.draw.line(self.trails, GRID, (0, i * self.cell), (self.width, i * self.cell))
        for row, col in zip(*(self.game.owner >= 0).nonzero()):
            self.paint_cell(row, col, int(self.game.owner[row, col]))

    def paint_cell(self, row, col, owner):
        rect = (col * self.cell, row * self.cell, self.cell, self.cell)
        pygame.draw.rect(self.trails, dim(COLOURS[owner % len(COLOURS)]), rect)

    def handle_key(self, key):
        if key == pygame.K_ESCAPE:
            self.save_record()
            return False
        if key == pygame.K_h:
            self.overlay = not self.overlay
            return True
        if self.replaying:
            steps = {pygame.K_RIGHT: 1, pygame.K_LEFT: -1, pygame.K_UP: 10, pygame.K_DOWN: -10,
                     pygame.K_PAGEUP: 100, pygame.K_PAGEDOWN: -100}
            if key in steps:
                self.show_turn(self.game.turn + steps[key])
            elif key == pygame.K_HOME:
                self.show_turn(0)
            elif key == pygame.K_END:
                self.show_turn(len(self.replaying["moves"]))
            elif key == pygame.K_SPACE:
                self.paused = not self.paused
            return True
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
        for rider in ([] if self.replaying else self.game.alive):
            play = self.players[rider.index][1]
            moves[rider.index] = (self.human_move(rider) if play is None
                                  else ask_agent(play, self.game, rider.index)[0])
        if self.replaying:
            self.show_turn(self.game.turn + 1)
            self.paused = self.game.turn >= len(self.replaying["moves"])
            return
        R.add_turn(self.record, moves, len(self.players))
        self.game.step(moves)
        if self.game.over:
            self.save_record()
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
        if not self.overlay or self.replaying:
            pass
        elif not self.started:
            self.banner(["Press a direction key or SPACE",
                         "SPACE pause · R restart · ESC quit"])
        elif self.game.over:
            lines = ["Game over"]
            for rider, rank in self.game.ranking():
                status = "alive" if rider.alive else f"out on turn {rider.death_turn}"
                lines.append(f"#{rank:g}  {rider.name}  {status}")
            lines.append("SPACE or R to play again · H hide this")
            self.banner(lines)
        elif self.paused:
            self.banner(["Paused"])
        pygame.display.flip()

    def draw_header(self):
        pygame.draw.rect(self.screen, (28, 31, 44), (0, 0, self.width, HEADER))
        title = (f"Replay turn {self.game.turn}/{len(self.replaying['moves'])}"
                 f"  ←/→ 1  ↑/↓ 10  PgUp/PgDn 100  SPACE play" if self.replaying
                 else f"Turn {self.game.turn}/{self.game.max_turns}")
        turn_text = self.font.render(title, True, TEXT)
        self.screen.blit(turn_text, (10, 8))
        x = 10
        for rider in self.game.riders:
            colour = COLOURS[rider.index % len(COLOURS)]
            label = rider.name if self.space is None else f"{rider.name} {self.space[rider.index]}"
            surface = self.font.render(label, True, colour if rider.alive else dim(colour, 0.35))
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
                    self.save_record()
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
    parser.add_argument("players", nargs="*", default=None,
                        help='"human" or a module with play(); default: human human')
    parser.add_argument("--size", type=int, default=128, help="board side in cells (default: 128)")
    parser.add_argument("--max-turns", type=int, default=2000, help="turn limit (default: 2000)")
    parser.add_argument("--speed", type=float, default=15, help="turns per second (default: 15)")
    parser.add_argument("--cell", type=int, default=None, help="cell size in pixels (default: fit the screen)")
    parser.add_argument("--seed", type=int, default=None, help="seed for starting positions (default: random)")
    parser.add_argument("--record-dir", default="recordings", help="where every game is saved")
    parser.add_argument("--no-record", action="store_true", help="save nothing")
    parser.add_argument("--replay", metavar="FILE", help="step through a saved game instead of playing")
    args = parser.parse_args(argv)
    if args.replay:
        if args.players:
            parser.error("--replay takes no players: they are in the file")
        return args
    args.players = args.players or ["human", "human"]
    if len(args.players) < 2:
        parser.error("need at least two players")
    if args.players.count("human") > len(CONTROLS):
        parser.error(f"at most {len(CONTROLS)} human players")
    return args


def main(argv=None):
    App(parse_args(argv)).run()


if __name__ == "__main__":
    main()
