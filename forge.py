import time
import threading
import sys
from enum import Enum
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich.live import Live

# Force UTF-8 output encoding for standard streams
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console()

class ForgeState(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    RUNNING_TOOL = "running_tool"
    TOOL_SUCCESS = "tool_success"
    TOOL_FAILURE = "tool_failure"
    PERMISSION_PROMPT = "permission_prompt"
    SUBAGENT_WORK = "subagent_work"
    WELCOME = "welcome"
    GOODBYE = "goodbye"

class Forge:
    def __init__(self):
        self.logo_lines = [
            "███████╗ ██████╗ ██████╗  ██████╗ ███████╗",
            "██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝",
            "█████╗  ██║   ██║██████╔╝██║  ███╗█████╗  ",
            "██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝  ",
            "██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗",
            "╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝"
        ]

    def get_logo(self, tick: int = 0) -> str:
        width = max(len(line) for line in self.logo_lines)
        colored_lines = []
        
        # Glowing gradient: Cyan/Blue -> Purple -> Pink
        start_color = (56, 189, 248)  # #38bdf8
        mid_color = (168, 85, 247)   # #a855f7
        end_color = (236, 72, 153)   # #ec4899
        
        for line in self.logo_lines:
            colored_chars = []
            for x, char in enumerate(line):
                if char.isspace():
                    colored_chars.append(char)
                    continue
                
                # Shift gradient based on tick for dynamic wave effect
                t = (x / (width - 1) + tick * 0.03) % 1.0 if width > 1 else 0.0
                
                if t < 0.5:
                    factor = t * 2.0
                    r = int(start_color[0] + (mid_color[0] - start_color[0]) * factor)
                    g = int(start_color[1] + (mid_color[1] - start_color[1]) * factor)
                    b = int(start_color[2] + (mid_color[2] - start_color[2]) * factor)
                else:
                    factor = (t - 0.5) * 2.0
                    r = int(mid_color[0] + (end_color[0] - mid_color[0]) * factor)
                    g = int(mid_color[1] + (end_color[1] - mid_color[1]) * factor)
                    b = int(mid_color[2] + (end_color[2] - mid_color[2]) * factor)
                    
                hex_color = f"#{r:02x}{g:02x}{b:02x}"
                colored_chars.append(f"[{hex_color}]{char}[/]")
            colored_lines.append("".join(colored_chars))
        return "\n".join(colored_lines)

    def get_welcome_panel(self, tick: int):
        logo = self.get_logo(tick)
        
        info_text = Text()
        info_text.append("\nTips for getting started:\n", style="white")
        info_text.append("1. Ask questions, edit files, or run commands.\n", style="dim")
        info_text.append("2. Be specific for the best results.\n", style="dim")
        info_text.append("3. /help for more information.\n", style="dim")
        
        grid = Table.grid(padding=0)
        grid.add_column("content")
        grid.add_row(Text.from_markup(logo))
        grid.add_row(info_text)
        return grid

    def animate_welcome(self, console_obj: Console, current_dir: str = "", duration_seconds: float = 1.0):
        steps = int(duration_seconds / 0.1)
        with Live(self.get_welcome_panel(0), console=console_obj, refresh_per_second=10) as live:
            for tick in range(steps):
                time.sleep(0.1)
                live.update(self.get_welcome_panel(tick))

class LiveStatusTracker:
    def __init__(self, forge: Forge, console_obj: Console, context_ratio: float = 0.0):
        self.forge = forge
        self.console = console_obj
        self.state = ForgeState.IDLE
        self.status_text = "Idle"
        self.logs = []
        self.active = False
        self.thread = None
        self.live = None
        self.tick = 0
        self.context_ratio = context_ratio

    def __enter__(self):
        self.active = True
        self.live = Live(
            self.get_panel(),
            console=self.console,
            auto_refresh=False
        )
        self.live.start()
        self.thread = threading.Thread(target=self._animate, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.active = False
        if self.thread:
            self.thread.join()
        if self.live:
            self.live.update(self.get_panel())
            self.live.stop()

    def update_state(self, state: ForgeState, status_text: str = None):
        self.state = state
        if status_text is not None:
            self.status_text = status_text

    def add_log(self, log_line: str, success: bool = True):
        color = "green" if success else "red"
        icon = "✓" if success else "❌"
        self.logs.append(f"[{color}]{icon} {log_line}[/]")
        self.state = ForgeState.TOOL_SUCCESS if success else ForgeState.TOOL_FAILURE
        time.sleep(0.35)

    def _animate(self):
        while self.active:
            self.live.update(self.get_panel())
            self.live.refresh()
            time.sleep(0.15)
            self.tick += 1

    def get_panel(self):
        log_text = Text()
        for log in self.logs:
            log_text.append(Text.from_markup(f"  {log}\n"))
            
        # Add the active line
        if self.state == ForgeState.THINKING:
            dots = "." * (1 + (self.tick % 3))
            log_text.append(Text.from_markup(f"  ● [yellow]{self.status_text}[/]{dots}"))
        elif self.state == ForgeState.RUNNING_TOOL:
            log_text.append(Text.from_markup(f"  ⚙️  [cyan]{self.status_text}[/]"))
        elif self.state == ForgeState.PERMISSION_PROMPT:
            log_text.append(Text.from_markup(f"  ❓  [magenta]{self.status_text}[/]"))
        elif self.state == ForgeState.TOOL_SUCCESS:
            log_text.append(Text.from_markup(f"  ✓ [green]{self.status_text}[/]"))
        elif self.state == ForgeState.TOOL_FAILURE:
            log_text.append(Text.from_markup(f"  ❌ [red]{self.status_text}[/]"))
        else:
            log_text.append(Text.from_markup(f"  ● {self.status_text}"))
            
        return log_text
