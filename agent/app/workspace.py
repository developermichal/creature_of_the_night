"""Workspace: one folder the agent may work in (plus its subfolders), nothing above it.

Opening a folder:
  - no here.md  -> create it with the rule
  - here.md     -> acknowledge it and follow the rule (its contents are NOT read yet)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

MARKER = "here.md"
MAX_READ_CHARS = 20_000
MAX_LIST = 300
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    ".pio", "build", "dist", ".idea", ".vscode",
}

MARKER_TEXT = """# Agent workspace

The agent works only in this folder and its subfolders.
It must never read or write anything above this folder.

Created: {date}
"""


class WorkspaceError(Exception):
    pass


# ---------- plain functions (used by the UI and by the tools) ----------

def open_workspace(path: str) -> tuple[Path, str]:
    """Resolve the folder, create here.md if missing. Returns (root, status)."""
    if not path or not path.strip():
        raise WorkspaceError("Enter a folder path.")
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise WorkspaceError(f"Not a folder: {root}")

    marker = root / MARKER
    if marker.exists():
        return root, f"Found `{MARKER}`: workspace rules apply."

    marker.write_text(
        MARKER_TEXT.format(date=datetime.now().strftime("%Y-%m-%d %H:%M")),
        encoding="utf-8",
    )
    return root, f"Created `{MARKER}`: this folder is now the workspace."


def safe_path(root: Path, rel: str) -> Path:
    """Resolve rel inside root. Blocks '..', absolute paths and symlinks pointing out."""
    root = Path(root).resolve()
    p = (root / (rel or ".")).resolve()
    if p != root and not p.is_relative_to(root):
        raise WorkspaceError(f"Path is outside the workspace: {rel}")
    return p


def list_files(root: Path, sub: str = ".") -> list[str]:
    root = Path(root).resolve()
    base = safe_path(root, sub)
    if not base.is_dir():
        raise WorkspaceError(f"Not a folder: {sub}")
    out: list[str] = []
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.is_file():
            out.append(rel.as_posix())
            if len(out) >= MAX_LIST:
                break
    return out


def read_text(root: Path, rel: str) -> str:
    p = safe_path(root, rel)
    if not p.is_file():
        raise WorkspaceError(f"File not found: {rel}")
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS] + f"\n\n[... truncated, file has {len(text)} chars]"
    return text


def write_text(root: Path, rel: str, content: str) -> str:
    p = safe_path(root, rel)
    if p == Path(root).resolve() / MARKER:
        raise WorkspaceError(f"{MARKER} is managed by the app and cannot be overwritten.")
    if p.is_dir():
        raise WorkspaceError(f"That is a folder: {rel}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {p.relative_to(Path(root).resolve()).as_posix()} ({len(content)} chars)"


def workspace_rule(root: str | Path) -> str:
    """Short rule added to the system prompt. Kept tiny on purpose."""
    return (
        f"Workspace: {root}\n"
        "You may only read and write files inside this folder and its subfolders, "
        "using relative paths. Never access anything above it. "
        f"Do not modify {MARKER}."
    )


# ---------- LangChain tools ----------

def _root(config: RunnableConfig) -> Path:
    root = (config or {}).get("configurable", {}).get("workspace_root")
    if not root:
        raise WorkspaceError("No workspace folder is open. Ask the user to open one.")
    return Path(root)


def build_workspace_tools():
    @tool("list_files")
    def list_files_tool(config: RunnableConfig, folder: str = ".") -> str:
        """List files in the workspace (or a subfolder of it). Paths are relative."""
        files = list_files(_root(config), folder)
        return "\n".join(files) if files else "(no files)"

    @tool("read_file")
    def read_file_tool(path: str, config: RunnableConfig) -> str:
        """Read a text file from the workspace. `path` is relative to the workspace."""
        return read_text(_root(config), path)

    @tool("write_file")
    def write_file_tool(path: str, content: str, config: RunnableConfig) -> str:
        """Create or overwrite a text file in the workspace. Creates subfolders as needed.
        `path` is relative to the workspace. `content` is the full file content."""
        return write_text(_root(config), path, content)

    return [list_files_tool, read_file_tool, write_file_tool]
