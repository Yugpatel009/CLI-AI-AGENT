import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Force UTF-8 output encoding for standard streams
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from tools.filesystem import list_files, read, write

# Rich imports
from rich.console import Console
from rich.panel import Panel
from forge import Forge, ForgeState, LiveStatusTracker
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

# Prompt toolkit imports
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.completion import WordCompleter

from ollama import Client
from llm.ollama_client import LLMError, generate

# Initialize Rich Console
console = Console()

PATH_HINT_WORDS = {
    "a",
    "an",
    "folder",
    "folders",
    "directory",
    "directories",
    "dir",
    "the",
    "directroy",
    "direcotry",
    "fodler",
    "fodlder",
    "foler",
}

THIS_FOLDER_WORDS = {
    "here",
    "this",
    "this folder",
    "this directory",
    "this dir",
    "current folder",
    "current directory",
    "current dir",
    "current",
}

PATH_CHAIN_PATTERN = re.compile(
    r"\s+(?:into|in\s+to|inside|then(?:\s+into)?|and\s+then(?:\s+into)?)\s+",
    re.IGNORECASE,
)

WELL_KNOWN_FOLDERS = {
    "desktop": Path.home() / "Desktop",
    "documents": Path.home() / "Documents",
    "downloads": Path.home() / "Downloads",
    "pictures": Path.home() / "Pictures",
    "videos": Path.home() / "Videos",
    "music": Path.home() / "Music",
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files and subdirectories in a given directory path. Returns the names of all items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The directory path to list. Use '.' for the current working directory.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and return the full text contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file path to read.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file with the given content. Parent directories are created automatically if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file path to write to.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The full content to write into the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command on the local machine and return its output. Use for running scripts, installing packages, compiling code, git commands, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
]

def normalize_path_arg(arg, default="."):
    path = arg.strip().strip("\"'") or default
    normalized = re.sub(r"\s+", " ", path)
    drive_match = re.fullmatch(
        r"(?i)(?:drive\s+([a-z])|([a-z])\s*(?::[\\/]?|[\\/]|drive|disk))",
        normalized,
    )

    if drive_match:
        drive_letter = drive_match.group(1) or drive_match.group(2)
        return f"{drive_letter.upper()}:\\"

    return path

def normalize_lookup_name(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

class Agent:
    def _check_anthropic_key(self):
        key = os.getenv("ANTHROPIC_API_KEY", "").strip().strip("\"'")
        if not key or key == "your-api-key-here":
            console.print(
                "[bold yellow]Warning:[/] ANTHROPIC_API_KEY is not set in `.env`.\n"
                "Please add your Anthropic API Key to `.env` using:\n"
                "[cyan]ANTHROPIC_API_KEY=\"your-actual-api-key\"[/cyan]"
            )

    def select_model(self):
        """
        Connects to Ollama, lists all available local models, and combines them
        with Claude models to let the user choose.
        """
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip().strip("\"'")
        if not host.startswith(("http://", "https://")):
            host = f"http://{host}"
            
        if "0.0.0.0" in host:
            host = host.replace("0.0.0.0", "127.0.0.1")
            
        client = Client(host=host)
        
        ollama_models = []
        try:
            response = client.list()
            ollama_models = response.get("models", [])
        except Exception as e:
            console.print(f"[yellow]Note: Could not connect to Ollama at {host}. Local models unavailable.[/yellow]")

        claude_models = [
            {"name": "claude-3-5-sonnet-latest", "provider": "Anthropic (Cloud)", "size": "N/A", "parameters": "High Intelligence"},
            {"name": "claude-3-5-haiku-latest", "provider": "Anthropic (Cloud)", "size": "N/A", "parameters": "Fast / Lightweight"},
            {"name": "claude-3-opus-latest", "provider": "Anthropic (Cloud)", "size": "N/A", "parameters": "Complex Reasoning"}
        ]

        table = Table(title="Available Models", show_header=True, header_style="bold magenta")
        table.add_column("No", style="cyan", justify="right")
        table.add_column("Model Name", style="green")
        table.add_column("Provider / Size", style="blue")
        table.add_column("Details / Parameters", style="dim")
        
        all_options = []
        
        # Add Ollama models
        if ollama_models:
            for model in ollama_models:
                name = getattr(model, "model", None) or getattr(model, "name", None) or (model.get("model") or model.get("name") if isinstance(model, dict) else "unknown")
                size = getattr(model, "size", 0) or (model.get("size", 0) if isinstance(model, dict) else 0)
                if size < 1024 * 1024 * 1024:
                    size_str = f"{size / (1024 * 1024):.1f} MB"
                else:
                    size_str = f"{size / (1024 * 1024 * 1024):.1f} GB"
                
                details = getattr(model, "details", None) or (model.get("details", {}) if isinstance(model, dict) else {})
                parameters = "N/A"
                if details:
                    parameters = getattr(details, "parameter_size", None) or getattr(details, "parameters", None) or (details.get("parameter_size") or details.get("parameters") if isinstance(details, dict) else "N/A")
                
                all_options.append({
                    "name": name,
                    "provider": f"Ollama ({size_str})",
                    "parameters": str(parameters),
                    "is_claude": False
                })

        # Add Claude models
        for m in claude_models:
            all_options.append({
                "name": m["name"],
                "provider": m["provider"],
                "parameters": m["parameters"],
                "is_claude": True
            })

        for idx, opt in enumerate(all_options, start=1):
            table.add_row(str(idx), opt["name"], opt["provider"], opt["parameters"])
            
        console.print(table)
        
        default_model = os.getenv("OLLAMA_MODEL", "").strip().strip("\"'")
        console.print(f"\nDefault model from .env: [cyan]{default_model}[/cyan]")
        
        while True:
            try:
                choice = input("Select a model by number (or press Enter to use default): ").strip()
                if not choice:
                    console.print(f"Using default model: [cyan]{default_model}[/cyan]")
                    selected_opt = next((opt for opt in all_options if opt["name"] == default_model), None)
                    if selected_opt and selected_opt["is_claude"]:
                        self._check_anthropic_key()
                    return default_model
                idx = int(choice) - 1
                if 0 <= idx < len(all_options):
                    selected_opt = all_options[idx]
                    selected_model = selected_opt["name"]
                    console.print(f"Selected model: [cyan]{selected_model}[/cyan]")
                    if selected_opt["is_claude"]:
                        self._check_anthropic_key()
                    return selected_model
                else:
                    console.print("[bold red]Invalid selection. Please enter a valid number.[/bold red]")
                
            except ValueError:
                console.print("[bold red]Invalid input. Please enter a number.[/bold red]")

    def __init__(self):
        self.forge = Forge()
        self.memory_file = Path("memory/conversation.json")
        self.system_prompt_file = Path("prompts/system.txt")
        self.current_dir = Path.cwd().resolve()
        
        # Ensure directories exist
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.system_prompt_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Ensure default model is loaded
        import llm.ollama_client
        default_model = getattr(llm.ollama_client, "OLLAMA_MODEL", "")
        
        self.system_prompt = self.load_system_prompt()
        self.messages = self.load_memory()
        
        # Setup prompt_toolkit session
        history_path = self.memory_file.parent / ".agent_history"
        completer = WordCompleter([
            "/ls", "/cd", "/read", "/run", "/help", "/exit", "/clear", "/system", "/reset", "/model"
        ], ignore_case=True)
        
        try:
            self.session = PromptSession(
                history=FileHistory(str(history_path)),
                completer=completer
            )
            self.use_fallback_prompt = False
        except Exception:
            # Fallback for non-interactive/non-TTY environments (like tests or IDE runners)
            self.use_fallback_prompt = True
            
        # Check Anthropic API key if default model is Claude
        if default_model.startswith("claude"):
            self._check_anthropic_key()

    def extract_drive_base(self, text):
        tokens = re.findall(r"[A-Za-z0-9_.:-]+", text)
        used_indexes = set()
        base = self.current_dir

        for index, token in enumerate(tokens):
            token_lower = token.lower().rstrip(":")
            if re.fullmatch(r"[a-z]:", token.lower()):
                base = Path(f"{token[0].upper()}:\\")
                used_indexes.add(index)
                break

            if re.fullmatch(r"[a-z]", token_lower):
                next_token = tokens[index + 1].lower() if index + 1 < len(tokens) else ""
                previous_token = tokens[index - 1].lower() if index > 0 else ""

                if next_token in {"drive", "disk"}:
                    base = Path(f"{token_lower.upper()}:\\")
                    used_indexes.update({index, index + 1})
                    break

                if previous_token in {"drive", "disk"}:
                    base = Path(f"{token_lower.upper()}:\\")
                    used_indexes.update({index - 1, index})
                    break

        remaining = " ".join(token for index, token in enumerate(tokens) if index not in used_indexes)
        return base, remaining

    def clean_path_hint(self, text):
        words = re.findall(r"[A-Za-z0-9_.:-]+", text)
        useful_words = [word for word in words if word.lower() not in PATH_HINT_WORDS]
        return " ".join(useful_words).strip()

    def find_child_path(self, base, hint, directories_only=True):
        target_name = normalize_lookup_name(hint)
        if not target_name:
            return base

        direct_path = base / hint
        if direct_path.exists() and (not directories_only or direct_path.is_dir()):
            return direct_path

        for ancestor in [base, *base.parents]:
            if normalize_lookup_name(ancestor.name) == target_name:
                return ancestor

        normalized_ancestors = {
            normalize_lookup_name(ancestor.name): ancestor
            for ancestor in [base, *base.parents]
            if ancestor.name
        }
        close_ancestor_matches = difflib.get_close_matches(
            target_name,
            normalized_ancestors.keys(),
            n=1,
            cutoff=0.72,
        )
        if close_ancestor_matches:
            return normalized_ancestors[close_ancestor_matches[0]]

        try:
            children = [
                child for child in base.iterdir()
                if not directories_only or child.is_dir()
            ]
        except Exception:
            return direct_path

        normalized_children = {
            normalize_lookup_name(child.name): child
            for child in children
        }

        if target_name in normalized_children:
            return normalized_children[target_name]

        target_words = target_name.split()
        containing_matches = [
            child
            for child in children
            if all(word in normalize_lookup_name(child.name).split() for word in target_words)
        ]

        if len(containing_matches) == 1:
            return containing_matches[0]

        close_matches = difflib.get_close_matches(
            target_name,
            normalized_children.keys(),
            n=1,
            cutoff=0.72,
        )
        if close_matches:
            return normalized_children[close_matches[0]]

        return direct_path

    def resolve_path_arg(self, arg, directories_only=True):
        raw_path = arg.strip().strip("\"'")
        if not raw_path:
            return self.current_dir

        # Check for "this folder", "here", "current directory" etc.
        if raw_path.lower() in THIS_FOLDER_WORDS:
            return self.current_dir

        # Check well-known folder names (desktop, documents, downloads, etc.)
        cleaned_name = self.clean_path_hint(raw_path).lower()
        if cleaned_name in WELL_KNOWN_FOLDERS:
            well_known = WELL_KNOWN_FOLDERS[cleaned_name]
            if well_known.exists():
                return well_known

        normalized_path = normalize_path_arg(raw_path, default="")
        path = Path(normalized_path)

        if path.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", normalized_path):
            return path

        relative_path = self.current_dir / normalized_path
        if relative_path.exists() and (not directories_only or relative_path.is_dir()):
            return relative_path

        base, remaining = self.extract_drive_base(raw_path)
        hint = self.clean_path_hint(remaining)
        if not hint:
            return base

        return self.find_child_path(base, hint, directories_only=directories_only)

    def resolve_chained_path(self, target_text):
        """Resolve a chained path like 'desktop into js folder' → Desktop/js"""
        segments = PATH_CHAIN_PATTERN.split(target_text)
        segments = [s.strip() for s in segments if s.strip()]

        if not segments:
            return self.current_dir

        # Resolve the first segment using full path resolution (includes well-known folders)
        base = self.resolve_path_arg(segments[0], directories_only=True)

        if not base.exists() or not base.is_dir():
            return base

        # Resolve remaining segments as subdirectories
        for segment in segments[1:]:
            hint = self.clean_path_hint(segment)
            if not hint:
                continue
            base = self.find_child_path(base, hint, directories_only=True)
            if not base.exists() or not base.is_dir():
                return base

        return base

    def extract_natural_target(self, text, action):
        cleaned = re.sub(r"\s+", " ", text.strip())
        if action == "list":
            match = re.search(r"(?i)\b(?:of|in|inside|into|from)\b\s+(.+)$", cleaned)
            if match:
                return match.group(1).strip()

            return re.sub(
                r"(?i)^\s*(?:please\s+)?(?:show|list|display|view|see|ls)\s*(?:me\s+)?(?:the\s+)?(?:files|folders|contents|content|directories|directory)?\s*",
                "",
                cleaned,
            ).strip()

        return re.sub(
            r"(?i)^\s*(?:please\s+)?(?:open|select|enter|cd|navigate\s+(?:to|into|in)|go\s+(?:to|into|in)|change\s+(?:directory\s+|folder\s+)?to|switch\s+to)\s+",
            "",
            cleaned,
        ).strip()

    def parse_natural_filesystem_command(self, text):
        normalized = normalize_lookup_name(text)
        if not normalized:
            return None

        list_words = {"show", "list", "display", "view", "see", "ls"}
        list_objects = {
            "content",
            "contents",
            "directory",
            "directories",
            "file",
            "files",
            "folder",
            "folders",
        }
        words = set(normalized.split())

        if re.match(r"^\s*(?:please\s+)?(?:ls|list)\b", text, re.IGNORECASE):
            return "list", self.extract_natural_target(text, "list")

        if words & list_words and (words & list_objects or normalized in list_words):
            return "list", self.extract_natural_target(text, "list")

        open_patterns = (
            r"^\s*(?:please\s+)?(?:open|select|enter|cd)\b",
            r"^\s*(?:please\s+)?(?:go|switch)\s+(?:to|into|in)\b",
            r"^\s*(?:please\s+)?change\s+(?:directory\s+|folder\s+)?to\b",
            r"^\s*(?:please\s+)?navigate\s+(?:to|into|in)\b",
        )
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in open_patterns):
            target = self.extract_natural_target(text, "open")
            if re.search(r"(?i)\b(?:drive|disk|folder|directory|dir)\b", target) or target:
                return "open", target

        # Direct folder name fallback: if input is an existing directory path, navigate to it
        stripped = text.strip().strip("\"'")
        if stripped:
            candidate = Path(stripped)
            if not candidate.is_absolute():
                candidate = self.current_dir / candidate
            if candidate.exists() and candidate.is_dir():
                return "open", stripped

        return None

    def handle_open_folder(self, arg):
        if PATH_CHAIN_PATTERN.search(arg):
            target = self.resolve_chained_path(arg)
        else:
            target = self.resolve_path_arg(arg, directories_only=True)
        if not target.exists():
            console.print(f"[bold red]Error:[/] Folder not found: {arg}")
            return
        if not target.is_dir():
            console.print(f"[bold red]Error:[/] Not a folder: {target}")
            return

        self.current_dir = target.resolve()
        console.print(f"[bold green]Current folder:[/] [cyan]{self.current_dir}[/cyan]")
        self.handle_ls("")

    def handle_natural_filesystem_command(self, user_input):
        # Strip compound trailing phrases like "and list its files", "then show contents"
        cleaned_input = re.sub(
            r"\s+(?:and|then)\s+(?:list|show|display|view|see)\s+(?:its\s+|the\s+|all\s+)?(?:files|folders|contents|content|directories)?\s*$",
            "",
            user_input,
            flags=re.IGNORECASE,
        ).strip()

        parsed = self.parse_natural_filesystem_command(cleaned_input)
        if not parsed:
            return False

        action, target = parsed
        if action == "list":
            self.handle_ls(target)
            return True

        if action == "open":
            self.handle_open_folder(target)
            return True

        return False
        
    def load_system_prompt(self):
        if self.system_prompt_file.exists():
            prompt = self.system_prompt_file.read_text(encoding="utf-8").strip()
            if prompt:
                return prompt

        return "You are a helpful CLI AI agent."

    def load_memory(self):
        if not self.memory_file.exists():
            return [{"role": "system", "content": self.system_prompt}]

        try:
            with open(self.memory_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return [{"role": "system", "content": self.system_prompt}]

        if isinstance(data, dict):
            messages = data.get("messages", [])
        elif isinstance(data, list):
            messages = data
        else:
            messages = []

        # Sanitize and truncate extremely long messages from history to prevent context overflow
        max_history_msg_len = 30000
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > max_history_msg_len:
                msg["content"] = content[:max_history_msg_len] + f"\n\n... [Content truncated to {max_history_msg_len} characters from history to prevent context overflow]"

        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        else:
            # Always update system prompt to the fresh one loaded from prompts/system.txt
            messages[0]["content"] = self.system_prompt

        return messages
        
    def save_memory(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.messages, f, indent=2)

    def print_welcome_banner(self):
        console.print(self.forge.get_welcome_panel(0))
        
        import llm.ollama_client
        model_name = getattr(llm.ollama_client, "OLLAMA_MODEL", "unknown-model")
        console.print(f"  Model: [bold cyan]{model_name}[/bold cyan]", style="dim")
        console.print(f"  Workspace: [bold cyan]{self.current_dir}[/bold cyan]\n", style="dim")

    def handle_ls(self, arg):
        target = self.resolve_path_arg(arg, directories_only=True)
        if not target.exists():
            console.print(f"[bold red]Error:[/] Path not found: {arg or self.current_dir}")
            return
        if not target.is_dir():
            console.print(f"[bold red]Error:[/] Not a directory: {target}")
            return
            
        table = Table(title=f"Files in [cyan]{target}[/cyan]", show_header=True, header_style="bold magenta")
        table.add_column("Name", style="bold")
        table.add_column("Type", style="dim")
        table.add_column("Size", justify="right")
        
        try:
            for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if item.is_dir():
                    table.add_row(f"[blue]{item.name}[/blue]", "Directory", "-")
                else:
                    size = item.stat().st_size
                    if size < 1024:
                        size_str = f"{size} B"
                    elif size < 1024 * 1024:
                        size_str = f"{size/1024:.1f} KB"
                    else:
                        size_str = f"{size/(1024*1024):.1f} MB"
                    table.add_row(f"[green]{item.name}[/green]", "File", size_str)
            console.print(table)
        except Exception as e:
            console.print(f"[bold red]Error listing directory:[/] {e}")

    def handle_read(self, arg):
        if not arg.strip():
            console.print("[bold red]Error:[/] Please specify a file path. Usage: /read <filename>")
            return
        target = self.resolve_path_arg(arg, directories_only=False)
        if not target.exists():
            console.print(f"[bold red]Error:[/] File not found: {arg}")
            return
        if target.is_dir():
            console.print(f"[bold red]Error:[/] {target} is a directory. Use /ls to list it.")
            return
            
        try:
            content = target.read_text(encoding="utf-8")
            lexer = target.suffix.lower().replace(".", "") or "txt"
            syntax = Syntax(content, lexer, theme="monokai", line_numbers=True)
            console.print(Panel(syntax, title=f"[bold]{target}[/bold]", border_style="green"))
        except Exception as e:
            console.print(f"[bold red]Error reading file {target}:[/] {e}")

    def handle_run(self, arg):
        cmd = arg.strip()
        if not cmd:
            console.print("[bold red]Error:[/] Please specify a command to run. Usage: /run <command>")
            return
            
        console.print(f"[bold dim]Running:[/] [cyan]{cmd}[/]")
        
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            output = result.stdout.strip()
            error = result.stderr.strip()
            
            if result.returncode == 0:
                border_style = "green"
                title = f"Command Succeeded (exit code 0)"
                content = output if output else "[italic green]Command completed with no output[/italic green]"
            else:
                border_style = "red"
                title = f"Command Failed (exit code {result.returncode})"
                content = error if error else output if output else "[italic red]Command failed with no output[/italic red]"
                
            console.print(Panel(content, title=title, border_style=border_style))
        except Exception as e:
            console.print(Panel(f"[bold red]Execution error:[/] {e}", title="Command Execution Failed", border_style="red"))

    def handle_system(self, arg):
        prompt_text = arg.strip()
        if not prompt_text:
            console.print(Panel(self.system_prompt, title="Current System Prompt", border_style="magenta"))
        else:
            self.system_prompt = prompt_text
            self.system_prompt_file.write_text(self.system_prompt, encoding="utf-8")
            self.messages = [{"role": "system", "content": self.system_prompt}]
            self.save_memory()
            console.print(f"[bold green]System prompt updated and conversation reset.[/]")

    def handle_reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.save_memory()
        console.print("[bold yellow]Conversation history has been reset.[/]")

    def handle_clear(self):
        console.clear()

    def _resolve_tool_path(self, path):
        """Resolve a path relative to current_dir if it is not absolute."""
        p = Path(path)
        if p.is_absolute():
            return p
        return self.current_dir / p

    def execute_tool(self, name, args):
        """Execute a tool by name with the given arguments. Returns a result string."""
        try:
            if name == "list_files":
                target = self._resolve_tool_path(args.get("path", "."))
                return list_files(str(target))

            elif name == "read_file":
                target = self._resolve_tool_path(args.get("path", ""))
                return read(str(target))

            elif name == "write_file":
                target = self._resolve_tool_path(args.get("path", ""))
                content = args.get("content", "")
                return write(str(target), content)

            elif name == "run_command":
                command = args.get("command", "")
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    cwd=str(self.current_dir),
                    encoding="utf-8",
                    errors="replace",
                )
                output = result.stdout.strip()
                error = result.stderr.strip()
                if result.returncode != 0:
                    return f"Command failed (exit code {result.returncode}):\n{error or output or 'No output'}"
                return output or "Command completed successfully (no output)."

            else:
                return f"Unknown tool: {name}"

        except Exception as e:
            return f"Error executing {name}: {e}"

    def handle_help(self):
        table = Table(title="Available Slash Commands", show_header=True, header_style="bold magenta")
        table.add_column("Command", style="cyan")
        table.add_column("Description", style="green")
        
        table.add_row("/ls <path>", "List files and directories in a path, e.g. /ls D drive")
        table.add_row("/cd <path>", "Select a folder, e.g. /cd D drive project folder")
        table.add_row("/read <file>", "Read and display the contents of a file with syntax highlighting")
        table.add_row("/run <cmd>", "Run a shell command on your local machine")
        table.add_row("/model", "List and select an Ollama model for this session")
        table.add_row("/system <prompt>", "Show or update the system prompt (resets chat if prompt is provided)")
        table.add_row("/reset", "Reset the conversation history")
        table.add_row("/clear", "Clear the terminal screen")
        table.add_row("/exit", "Exit the CLI AI Agent")
        table.add_row("/help", "Show this help table")
        table.add_row("open project folder", "Plain English: select a folder and list it")
        table.add_row("show files", "Plain English: list the current folder")
        
        console.print(table)

    def run(self):
        self.handle_clear()
        self.print_welcome_banner()
        
        while True:
            try:
                # Get current workspace name and status info
                workspace_name = self.current_dir.name or str(self.current_dir)
                import llm.ollama_client
                model_name = getattr(llm.ollama_client, "OLLAMA_MODEL", "unknown")
                # Calculate current context percentage
                total_chars = sum(len(m.get("content", "")) for m in self.messages)
                estimated_tokens = total_chars // 4
                context_percent = min(100, int((estimated_tokens / 8000) * 100))

                if self.use_fallback_prompt:
                    console.print(f"[dim][{model_name} | {context_percent}%][/] [bold #D97706]{workspace_name}[/] ❯ ", end="")
                    user_input = input()
                else:
                    prompt_html = (
                        f"<style fg='#888888'>[{model_name} | {context_percent}%]</style> "
                        f"<b><style fg='#D97706'>{workspace_name}</style></b> ❯ "
                    )
                    user_input = self.session.prompt(HTML(prompt_html))
            except KeyboardInterrupt:
                console.print("")
                continue
            except EOFError:
                console.print("\n[bold yellow]Goodbye![/]")
                break
                
            user_input = user_input.strip()
            if not user_input:
                continue
            
            # Handle exit/quit commands
            if user_input.lower() in ("exit", "quit") or user_input == "/exit":
                console.print("[bold yellow]Goodbye![/]")
                break
                
            # Handle slash commands
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) > 1 else ""
                
                if cmd == "/ls":
                    self.handle_ls(arg)
                elif cmd == "/cd":
                    self.handle_open_folder(arg)
                elif cmd == "/read":
                    self.handle_read(arg)
                elif cmd == "/run":
                    self.handle_run(arg)
                elif cmd == "/model":
                    selected_model = self.select_model()
                    if selected_model:
                        import llm.ollama_client
                        llm.ollama_client.OLLAMA_MODEL = selected_model
                elif cmd == "/system":
                    self.handle_system(arg)
                elif cmd == "/reset":
                    self.handle_reset()
                elif cmd == "/clear":
                    self.handle_clear()
                elif cmd == "/help":
                    self.handle_help()
                else:
                    console.print(f"[bold red]Unknown command:[/] {cmd}. Type [bold]/help[/] for a list of commands.")
                continue

            if self.handle_natural_filesystem_command(user_input):
                continue
            
            # Normal chat input — with tool-calling loop
            self.messages.append({"role": "user", "content": user_input})

            # Calculate context ratio (ratio of estimated tokens to limit of 8000)
            total_chars = sum(len(m.get("content", "")) for m in self.messages)
            estimated_tokens = total_chars // 4
            context_ratio = min(1.0, estimated_tokens / 8000)

            tracker = LiveStatusTracker(self.forge, console, context_ratio)
            max_tool_rounds = 10
            errored = False
            answer = ""

            with tracker:
                for tool_round in range(1, max_tool_rounds + 1):
                    try:
                        spinner = "Thinking" if tool_round == 1 else "Processing"
                        tracker.update_state(ForgeState.THINKING, spinner)
                        response_msg = generate(self.messages, tools=TOOL_SCHEMAS)
                    except LLMError as exc:
                        if tool_round == 1:
                            self.messages.pop()  # remove user message
                        tracker.update_state(ForgeState.TOOL_FAILURE, f"LLM Error: {exc}")
                        errored = True
                        break
                    except Exception as exc:
                        if tool_round == 1:
                            self.messages.pop()
                        tracker.update_state(ForgeState.TOOL_FAILURE, f"Error: {exc}")
                        errored = True
                        break

                    self.messages.append(response_msg)

                    tool_calls = response_msg.get("tool_calls")
                    if not tool_calls:
                        answer = response_msg.get("content", "")
                        tracker.update_state(ForgeState.TOOL_SUCCESS, "Done.")
                        break

                    # Execute each tool call and feed results back
                    for tc in tool_calls:
                        func_name = tc["function"]["name"]
                        func_args = tc["function"]["arguments"]
                        tc_id = tc.get("id") or f"call_{tool_round}"

                        if func_name == "run_command":
                            cmd_str = func_args.get("command", "")
                            tracker.update_state(ForgeState.RUNNING_TOOL, f"Running command: {cmd_str}")
                        elif func_name == "read_file":
                            path_str = func_args.get("path", "")
                            tracker.update_state(ForgeState.RUNNING_TOOL, f"Reading file: {path_str}")
                        elif func_name == "write_file":
                            path_str = func_args.get("path", "")
                            tracker.update_state(ForgeState.RUNNING_TOOL, f"Writing file: {path_str}")
                        else:
                            tracker.update_state(ForgeState.RUNNING_TOOL, f"Running tool {func_name}")

                        result = self.execute_tool(func_name, func_args)

                        success = not ("failed" in str(result).lower() or "error" in str(result).lower())
                        tracker.add_log(f"{func_name} completed.", success=success)

                        result_str = str(result)
                        max_chars = 30000
                        if len(result_str) > max_chars:
                            result_str = result_str[:max_chars] + f"\n\n... [Output truncated to {max_chars} characters to prevent context overflow. Use specific queries or read parts of the file to see more.]"

                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": func_name,
                            "content": result_str
                        })

                    if response_msg.get("content"):
                        tracker.add_log("Received intermediate text.", success=True)
            
            if not errored and answer:
                console.print("")
                console.print(Markdown(answer))
                console.print("")

            if not errored:
                self.save_memory()
