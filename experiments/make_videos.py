#!/usr/bin/env python3
"""Render short demo clips of the DQN agent at different training stages.

Requires the models produced by ``experiments/run_experiments.py`` and
``ffmpeg`` on PATH.  Each clip shows the agent (Blue) playing RandomAgent (Red)
in the pygame window.  Outputs ``videos/dqn_<stage>.mp4`` and a smaller inline
``videos/dqn_<stage>.gif``.
"""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pygame

from agent import RandomAgent
from connect_four import BLUE_WIN, RED_WIN, ConnectFour
from game_session import GameSession, PlayerSlot
from rl_agent import DQNAgent

VIDEOS_DIR = ROOT / "videos"
MODELS_DIR = ROOT / "experiments" / "models"

WIDTH = 720
HEIGHT = 720
FPS = 30
INTRO_FRAMES = 24  # 0.8 s empty board
MOVE_FRAMES = 21  # 0.7 s per position
END_FRAMES = 75  # 2.5 s result banner

STAGES = [
    {
        "name": "early",
        "model": "stage_early.npz",
        "caption": "Early training - episode 500",
        "preferred": ("loss", "draw", "win"),
    },
    {
        "name": "middle",
        "model": "stage_mid.npz",
        "caption": "Middle training - episode 3000",
        "preferred": ("win",),
    },
    {
        "name": "final",
        "model": "main_best.npz",
        "caption": "Final selected model",
        "preferred": ("win",),
    },
]


def play_vs_random(agent: DQNAgent, seed: int) -> tuple[list[int], int]:
    game = ConnectFour()
    opponent = RandomAgent(seed=seed)
    moves: list[int] = []
    while not game.is_terminal:
        if game.current_player == 1:  # BLUE
            action = agent.take_action(game)
        else:
            action = opponent.take_action(game)
        moves.append(int(action))
        game.act(action)
    return moves, game.get_win_status()


def outcome_of(status: int) -> str:
    if status == BLUE_WIN:
        return "win"
    if status == RED_WIN:
        return "loss"
    return "draw"


def choose_game(agent: DQNAgent, preferred: tuple[str, ...]) -> tuple[int, list[int], int]:
    games = [(seed, *play_vs_random(agent, seed)) for seed in range(40)]
    for wanted in preferred:
        for seed, moves, status in games:
            if outcome_of(status) == wanted:
                return seed, moves, status
    seed, moves, status = games[0]
    return seed, moves, status


def _init_window_fonts(view) -> None:
    view._title_font = pygame.font.Font(None, 42)
    view._status_font = pygame.font.Font(None, 28)
    view._small_font = pygame.font.Font(None, 19)
    view._button_font = pygame.font.Font(None, 24)
    view._banner_font = pygame.font.Font(None, 42)
    view._banner_small_font = pygame.font.Font(None, 23)


def _captioned_frame(screen, view, caption_font, caption: str) -> bytes:
    view._draw(screen)
    text = caption_font.render(caption, True, (250, 204, 21))
    padding_x, height = 12, 30
    rect = pygame.Rect(
        WIDTH - 36 - text.get_width() - 2 * padding_x,
        14,
        text.get_width() + 2 * padding_x,
        height,
    )
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, (15, 23, 42, 205), panel.get_rect(), border_radius=10)
    pygame.draw.rect(panel, (250, 204, 21, 170), panel.get_rect(), 1, border_radius=10)
    screen.blit(panel, rect.topleft)
    screen.blit(text, (rect.left + padding_x, rect.top + (height - text.get_height()) // 2))
    return pygame.image.tostring(screen, "RGB")


def render_clip(stage: dict, agent: DQNAgent, screen) -> None:
    seed, moves, status = choose_game(agent, stage["preferred"])
    print(
        f"{stage['name']}: seed={seed} outcome={outcome_of(status)} moves={len(moves)}"
    )

    session = GameSession(
        PlayerSlot.computer(agent, f"DQN ({stage['name']})"),
        PlayerSlot.computer(RandomAgent(seed=seed), "Random"),
    )
    import window as window_module

    view = window_module.ConnectFourWindow(session, agent_delay_ms=0, fps=FPS)
    view._screen = screen
    _init_window_fonts(view)
    view._launch_game()
    caption_font = pygame.font.Font(None, 24)

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = VIDEOS_DIR / f"dqn_{stage['name']}.mp4"
    gif_path = VIDEOS_DIR / f"dqn_{stage['name']}.gif"
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None

        def emit(frames: int) -> None:
            payload = _captioned_frame(screen, view, caption_font, stage["caption"])
            for _ in range(frames):
                encoder.stdin.write(payload)

        emit(INTRO_FRAMES)
        for move in moves:
            session.game.act(move)
            emit(MOVE_FRAMES)
        emit(END_FRAMES)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while encoding {mp4_path}")

    # Smaller GIF for inline display in the README.
    with tempfile.TemporaryDirectory() as directory:
        palette = Path(directory) / "palette.png"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                "fps=6,scale=380:-1:flags=lanczos,palettegen=stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(palette),
                "-lavfi",
                "fps=6,scale=380:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
                "-loop",
                "0",
                str(gif_path),
            ],
            check=True,
        )

    print(
        f"  wrote {mp4_path.relative_to(ROOT)} ({mp4_path.stat().st_size / 1024:.0f} KB) "
        f"and {gif_path.relative_to(ROOT)} ({gif_path.stat().st_size / 1024:.0f} KB)"
    )


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to render the demo clips", file=sys.stderr)
        return 1
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        for stage in STAGES:
            path = MODELS_DIR / stage["model"]
            if not path.exists():
                print(
                    f"missing model {path}; run experiments/run_experiments.py first",
                    file=sys.stderr,
                )
                return 1
            render_clip(stage, DQNAgent.load(path), screen)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
