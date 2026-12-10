"""Chat + workspace UI for the LangGraph agent.

pip install gradio
python -m app.ui   ->  http://localhost:7860

Put this file next to graph.py / workspace.py in your package, and adjust the
Settings / KnowledgeBase construction to match your own code.
"""

from pathlib import Path

import gradio as gr
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from .config import Settings
from .graph import build_graph
from .kb import KnowledgeBase
from .workspace import WorkspaceError, list_files, open_workspace, read_text, write_text

settings = Settings()
kb = KnowledgeBase(settings)
graph = build_graph(settings, kb, MemorySaver())

LANG_BY_EXT = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".ts": "typescript",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".ino": "cpp",
    ".yaml": "yaml", ".yml": "yaml", ".json": "json", ".md": "markdown",
    ".html": "html", ".css": "css", ".sh": "shell",
}


def _lang(rel: str):
    name = Path(rel).name.lower()
    if name.startswith("dockerfile"):
        return "dockerfile"
    return LANG_BY_EXT.get(Path(rel).suffix.lower())


# ---------- workspace handlers ----------

def on_open(path):
    try:
        root, note = open_workspace(path)
        files = list_files(root)
        return str(root), f"**{root}**  \n{note}", gr.update(choices=files, value=None)
    except WorkspaceError as e:
        return None, f"⚠️ {e}", gr.update(choices=[], value=None)


def on_refresh(root):
    if not root:
        return gr.update(choices=[])
    return gr.update(choices=list_files(Path(root)))


def on_load(root, rel):
    if not root or not rel:
        return gr.update(), "Open a folder and pick a file."
    try:
        return gr.update(value=read_text(Path(root), rel), language=_lang(rel)), f"Loaded `{rel}`"
    except WorkspaceError as e:
        return gr.update(), f"⚠️ {e}"


def on_save(root, rel, content):
    if not root or not rel:
        return "Open a folder and enter a file name.", gr.update()
    try:
        msg = write_text(Path(root), rel, content or "")
        return msg, gr.update(choices=list_files(Path(root)), value=rel)
    except WorkspaceError as e:
        return f"⚠️ {e}", gr.update()


# ---------- chat ----------

def add_user(message, history):
    return "", history + [{"role": "user", "content": message}]


async def bot(history, root, use_kb, request: gr.Request):
    message = history[-1]["content"]
    history = history + [{"role": "assistant", "content": ""}]

    config = {
        "configurable": {
            # new folder = new conversation thread
            "thread_id": f"{request.session_hash}:{root or 'no-folder'}",
            "use_kb": use_kb,
            "workspace_root": root,
        }
    }
    inputs = {"messages": [HumanMessage(content=message)], "tool_rounds": 0}

    notes, answer = "", ""
    async for chunk, meta in graph.astream(inputs, config, stream_mode="messages"):
        node = meta.get("langgraph_node")
        if node == "tools":
            notes += f"_🔧 {chunk.name}_  \n"
        elif node == "agent" and isinstance(chunk, AIMessageChunk) \
                and isinstance(chunk.content, str) and chunk.content:
            answer += chunk.content
        else:
            continue
        history[-1]["content"] = (notes + "\n" if notes else "") + answer
        yield history


# ---------- layout ----------

with gr.Blocks(title="Qwen3-Coder Agent") as demo:
    root_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(type="messages", height=640, show_copy_button=True)
            msg = gr.Textbox(placeholder="Ask something…", show_label=False)
            use_kb = gr.Checkbox(value=True, label="Use knowledge base")

        with gr.Column(scale=2):
            folder = gr.Textbox(label="Workspace folder", placeholder="/home/me/projects/esp32-weather")
            open_btn = gr.Button("Open folder", variant="primary")
            ws_status = gr.Markdown("No folder open.")

            with gr.Row():
                file_pick = gr.Dropdown(
                    label="File (pick, or type a new name)",
                    choices=[], allow_custom_value=True, scale=4,
                )
                refresh_btn = gr.Button("↻", scale=1, min_width=40)

            editor = gr.Code(label="Editor", interactive=True, lines=22)
            with gr.Row():
                load_btn = gr.Button("Load")
                save_btn = gr.Button("Save", variant="primary")
            file_status = gr.Markdown()

    open_btn.click(on_open, folder, [root_state, ws_status, file_pick])
    folder.submit(on_open, folder, [root_state, ws_status, file_pick])
    refresh_btn.click(on_refresh, root_state, file_pick)
    load_btn.click(on_load, [root_state, file_pick], [editor, file_status])
    file_pick.select(on_load, [root_state, file_pick], [editor, file_status])
    save_btn.click(on_save, [root_state, file_pick, editor], [file_status, file_pick])

    msg.submit(add_user, [msg, chatbot], [msg, chatbot]).then(
        bot, [chatbot, root_state, use_kb], chatbot
    ).then(on_refresh, root_state, file_pick)  # show files the agent created


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
