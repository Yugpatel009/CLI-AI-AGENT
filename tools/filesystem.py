from pathlib import Path


def list_files(path="."):
    target = Path(path)
    if not target.exists():
        return f"Path not found: {path}"
    if not target.is_dir():
        return f"Not a directory: {path}"

    return "\n".join(item.name for item in target.iterdir())


def read(path):
    target = Path(path)
    if not target.exists():
        return f"File not found: {path}"
    if target.is_dir():
        return f"Cannot read directory: {path}"

    return target.read_text(encoding="utf-8")


def write(path, content):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path}"
