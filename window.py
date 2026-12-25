"""Pygame window for Connect Four.

This module is presentation and input only: it owns no game rules.  It reads
state from a :class:`game_session.GameSession`, forwards human clicks/keys as
move requests, and lets the session apply moves (including agent moves).
"""

from __future__ import annotations

import pygame

from agent import Agent
from connect_four import (
    BLUE,
    BLUE_WIN,
    COLUMNS,
    CONTINUE,
    EMPTY,
    RED,
    RED_WIN,
    ROWS,
    STALEMATE,
)
from game_session import GameSession, PlayerSlot, SessionError

# ----------------------------------------------------------------------
# Layout and palette
# ----------------------------------------------------------------------
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 720

CELL = 88
BOARD_LEFT = (WINDOW_WIDTH - COLUMNS * CELL) // 2
BOARD_TOP = 104
BOARD_WIDTH = COLUMNS * CELL
BOARD_HEIGHT = ROWS * CELL
HOLE_RADIUS = 36
PIECE_RADIUS = 33
PANEL_RECT = pygame.Rect(BOARD_LEFT - 12, BOARD_TOP - 12, BOARD_WIDTH + 24, BOARD_HEIGHT + 24)

BACKGROUND = (15, 23, 42)
BOARD_SHADOW = (2, 6, 23)
BOARD_COLOR = (37, 99, 235)
HOLE_COLOR = (241, 245, 249)
TEXT_COLOR = (248, 250, 252)
MUTED_COLOR = (148, 163, 184)
GOLD = (250, 204, 21)

BLUE_MAIN = (59, 130, 246)
BLUE_SHADE = (29, 78, 216)
BLUE_LIGHT = (147, 197, 253)
RED_MAIN = (239, 68, 68)
RED_SHADE = (185, 28, 28)
RED_LIGHT = (252, 165, 165)

PIECE_COLORS = {
    BLUE: (BLUE_MAIN, BLUE_SHADE, BLUE_LIGHT),
    RED: (RED_MAIN, RED_SHADE, RED_LIGHT),
}

_running = False


def close() -> None:
    """Request that a running window loop stop (kept for compatibility)."""
    global _running
    _running = False


def _default_session() -> GameSession:
    return GameSession(
        PlayerSlot.human("Human"),
        PlayerSlot.computer(Agent()),
    )


def display(session: GameSession | None = None) -> None:
    """Show the interactive window for ``session``.

    With no session, starts a Human (Blue) vs built-in Agent (Red) game.
    """
    ConnectFourWindow(session or _default_session()).run()


class ConnectFourWindow:
    """Interactive pygame view/controller for one :class:`GameSession`."""

    def __init__(
        self,
        session: GameSession,
        *,
        agent_delay_ms: int = 450,
        fps: int = 60,
    ) -> None:
        self.session = session
        self.agent_delay_ms = max(0, int(agent_delay_ms))
        self.fps = fps

        self._screen: pygame.Surface | None = None
        self._title_font: pygame.font.Font | None = None
        self._status_font: pygame.font.Font | None = None
        self._small_font: pygame.font.Font | None = None
        self._button_font: pygame.font.Font | None = None
        self._banner_font: pygame.font.Font | None = None
        self._banner_small_font: pygame.font.Font | None = None
        self._agent_timer_ms = 0.0
        self._notice: str | None = None
        self._notice_ms = 0.0

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Open the window and run until the user closes it."""
        global _running

        pygame.init()
        try:
            self._screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
            pygame.display.set_caption("Connect Four")
            self._title_font = pygame.font.Font(None, 42)
            self._status_font = pygame.font.Font(None, 28)
            self._small_font = pygame.font.Font(None, 19)
            self._button_font = pygame.font.Font(None, 24)
            self._banner_font = pygame.font.Font(None, 42)
            self._banner_small_font = pygame.font.Font(None, 23)
            clock = pygame.time.Clock()

            _running = True
            self._launch_game()
            while _running:
                dt = min(clock.tick(self.fps), 100)
                self._handle_events()
                if not _running:
                    break
                self._update(dt)
                self._draw(self._screen)
                pygame.display.flip()
        finally:
            _running = False
            self._screen = None
            pygame.quit()

    def _launch_game(self) -> None:
        self._agent_timer_ms = 0.0
        self._notice = None
        self._notice_ms = 0.0

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def _handle_events(self) -> None:
        global _running

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                _running = False
                return

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    _running = False
                    return
                if event.key == pygame.K_r:
                    self._restart()
                elif pygame.K_1 <= event.key <= pygame.K_7:
                    self._try_human_move(event.key - pygame.K_1)
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._new_game_rect().collidepoint(event.pos):
                    self._restart()
                    continue
                column = self._column_at(event.pos)
                if column is not None:
                    self._try_human_move(column)

    def _restart(self) -> None:
        self.session.reset()
        self._launch_game()

    def _try_human_move(self, column: int) -> None:
        if self.session.is_terminal or not self.session.is_human_turn:
            return
        if not self.session.game.is_valid_action(column):
            self._show_notice(f"Column {column + 1} is full - pick another.")
            return
        try:
            self.session.human_move(column)
        except SessionError as exc:
            self._show_notice(str(exc))
        else:
            self._notice = None
            self._notice_ms = 0.0
            self._agent_timer_ms = 0.0

    def _show_notice(self, message: str, duration_ms: float = 1800.0) -> None:
        self._notice = message
        self._notice_ms = duration_ms

    def _column_at(self, position: tuple[int, int]) -> int | None:
        x, y = position
        if not (BOARD_TOP <= y < BOARD_TOP + BOARD_HEIGHT):
            return None
        if not (BOARD_LEFT <= x < BOARD_LEFT + BOARD_WIDTH):
            return None
        return (x - BOARD_LEFT) // CELL

    def _hover_column(self) -> int | None:
        if self._screen is None or not self.session.is_human_turn:
            return None
        column = self._column_at(pygame.mouse.get_pos())
        if column is None or not self.session.game.is_valid_action(column):
            return None
        return column

    @staticmethod
    def _new_game_rect() -> pygame.Rect:
        return pygame.Rect(WINDOW_WIDTH - 40 - 148, 662, 148, 38)

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------
    def _update(self, dt_ms: float) -> None:
        if self._notice_ms > 0:
            self._notice_ms = max(0.0, self._notice_ms - dt_ms)
            if self._notice_ms == 0:
                self._notice = None

        if self.session.is_terminal:
            self._agent_timer_ms = 0.0
            return

        slot = self.session.current_slot
        if slot.is_human:
            self._agent_timer_ms = 0.0
            return

        self._agent_timer_ms += dt_ms
        if self._agent_timer_ms < self.agent_delay_ms:
            return

        self._agent_timer_ms = 0.0
        try:
            self.session.agent_move()
        except SessionError as exc:
            self._show_notice(str(exc), 3000.0)
            return

        if self.session.last_error:
            self._show_notice(self.session.last_error, 3000.0)
        else:
            self._notice = None
            self._notice_ms = 0.0

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw(self, screen: pygame.Surface) -> None:
        screen.fill(BACKGROUND)
        self._draw_header(screen)
        self._draw_board(screen)
        self._draw_footer(screen)
        if self.session.is_terminal:
            self._draw_result_banner(screen)

    def _status_color(self) -> tuple[int, int, int]:
        status = self.session.game.get_win_status()
        if status == BLUE_WIN:
            return BLUE_LIGHT
        if status == RED_WIN:
            return RED_LIGHT
        if status == STALEMATE:
            return GOLD
        return BLUE_LIGHT if self.session.current_player == BLUE else RED_LIGHT

    def _draw_header(self, screen: pygame.Surface) -> None:
        assert self._title_font is not None and self._status_font is not None
        title = self._title_font.render("CONNECT FOUR", True, TEXT_COLOR)
        screen.blit(title, (40, 10))

        color = self._status_color()
        pygame.draw.circle(screen, color, (48, 70), 7)
        status_text = _ellipsize(
            self._status_font,
            self.session.status_text(),
            WINDOW_WIDTH - 66 - 40,
        )
        status = self._status_font.render(status_text, True, color)
        screen.blit(status, (64, 56))

    def _draw_board(self, screen: pygame.Surface) -> None:
        # Soft panel shadow, then the board itself.
        shadow_rect = PANEL_RECT.move(0, 6)
        pygame.draw.rect(screen, BOARD_SHADOW, shadow_rect, border_radius=28)
        pygame.draw.rect(screen, BOARD_COLOR, PANEL_RECT, border_radius=28)

        game = self.session.game
        board = game.get_board()
        hover_column = self._hover_column()
        hover_row = game.get_landing_row(hover_column) if hover_column is not None else None

        # Subtle column highlight under the holes for the hovered column.
        if hover_column is not None:
            highlight = pygame.Surface((CELL, BOARD_HEIGHT), pygame.SRCALPHA)
            highlight.fill((255, 255, 255, 24))
            screen.blit(
                highlight,
                (BOARD_LEFT + hover_column * CELL, BOARD_TOP),
            )

        winning_line = set(game.get_winning_line())
        last_move = game.get_last_move()

        for column in range(COLUMNS):
            for row in range(ROWS):
                center = _cell_center(column, row)
                pygame.draw.circle(screen, HOLE_COLOR, center, HOLE_RADIUS)

                piece = board[column][row]
                if piece != EMPTY:
                    self._draw_piece(screen, center, piece, PIECE_RADIUS)

                if (column, row) in winning_line:
                    pygame.draw.circle(screen, GOLD, center, PIECE_RADIUS, 5)
                elif last_move == (column, row) and piece != EMPTY:
                    pygame.draw.circle(screen, (255, 255, 255), center, 5)

        # Ghost piece where the hovered column would drop.
        if hover_column is not None and hover_row is not None:
            ghost_center = _cell_center(hover_column, hover_row)
            main_color, _, _ = PIECE_COLORS[self.session.current_player]
            ghost = pygame.Surface((HOLE_RADIUS * 2, HOLE_RADIUS * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                ghost,
                (*main_color, 125),
                (HOLE_RADIUS, HOLE_RADIUS),
                PIECE_RADIUS,
            )
            screen.blit(
                ghost,
                (ghost_center[0] - HOLE_RADIUS, ghost_center[1] - HOLE_RADIUS),
            )
            pygame.draw.circle(screen, GOLD, ghost_center, HOLE_RADIUS, 2)

    @staticmethod
    def _draw_piece(
        screen: pygame.Surface,
        center: tuple[int, int],
        piece: int,
        radius: int,
    ) -> None:
        main_color, shade_color, light_color = PIECE_COLORS[piece]
        cx, cy = center
        pygame.draw.circle(screen, shade_color, (cx, cy + 3), radius)
        pygame.draw.circle(screen, main_color, center, radius)

        sheen = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
        origin = (radius + 2, radius + 2)
        pygame.draw.circle(sheen, (*light_color, 95), (origin[0] - 11, origin[1] - 12), 9)
        screen.blit(sheen, (cx - origin[0], cy - origin[1]))

    def _draw_footer(self, screen: pygame.Surface) -> None:
        assert self._small_font is not None
        assert self._button_font is not None

        button = self._new_game_rect()
        mouse = pygame.mouse.get_pos()
        button_hover = button.collidepoint(mouse)
        button_color = (96, 165, 250) if button_hover else (59, 130, 246)
        pygame.draw.rect(screen, button_color, button, border_radius=12)
        label = self._button_font.render("New Game (R)", True, TEXT_COLOR)
        screen.blit(
            label,
            (
                button.centerx - label.get_width() // 2,
                button.centery - label.get_height() // 2,
            ),
        )

        max_width = button.left - 16 - 40
        if self._notice:
            message = self._notice
            color = GOLD
        else:
            message = "Click a column or press 1-7   |   R: new game   |   Esc: quit"
            color = MUTED_COLOR
        message = _ellipsize(self._small_font, message, max_width)
        footer = self._small_font.render(message, True, color)
        screen.blit(footer, (40, 662 + (38 - footer.get_height()) // 2))

    def _draw_result_banner(self, screen: pygame.Surface) -> None:
        assert self._banner_font is not None and self._banner_small_font is not None
        width, height = 560, 108
        rect = pygame.Rect(
            (WINDOW_WIDTH - width) // 2,
            int(BOARD_TOP + BOARD_HEIGHT / 2) - height // 2,
            width,
            height,
        )
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        pygame.draw.rect(overlay, (15, 23, 42, 235), overlay.get_rect(), border_radius=22)
        pygame.draw.rect(
            overlay,
            (*self._status_color(), 255),
            overlay.get_rect(),
            2,
            border_radius=22,
        )
        screen.blit(overlay, rect.topleft)

        color = self._status_color()
        title_text = _ellipsize(self._banner_font, self.session.status_text(), width - 36)
        title = self._banner_font.render(title_text, True, color)
        screen.blit(
            title,
            (rect.centerx - title.get_width() // 2, rect.top + 16),
        )

        hint = self._banner_small_font.render(
            "Press R or click New Game to play again",
            True,
            TEXT_COLOR,
        )
        screen.blit(
            hint,
            (rect.centerx - hint.get_width() // 2, rect.top + 66),
        )


def _cell_center(column: int, row: int) -> tuple[int, int]:
    return (
        BOARD_LEFT + column * CELL + CELL // 2,
        BOARD_TOP + row * CELL + CELL // 2,
    )


def _ellipsize(font: pygame.font.Font, text: str, max_width: int) -> str:
    """Shorten ``text`` with an ellipsis until it fits within ``max_width``."""
    if font.size(text)[0] <= max_width:
        return text

    ellipsis = "..."
    if font.size(ellipsis)[0] > max_width:
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if font.size(text[:mid] + ellipsis)[0] <= max_width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + ellipsis


if __name__ == "__main__":
    display()
