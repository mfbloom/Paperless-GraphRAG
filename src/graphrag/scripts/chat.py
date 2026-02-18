"""
CLI chat client for the GraphRAG server.

Usage:
    uv run graphrag-chat
    uv run graphrag-chat --url http://localhost:8080
"""
import json

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.theme import Theme

THEME = Theme({
    "user": "bold cyan",
    "assistant": "bold green",
    "system": "dim italic",
    "error": "bold red",
})

console = Console(theme=THEME)

HELP_TEXT = """
[bold]Commands:[/bold]
  [cyan]/clear[/cyan]   — Clear conversation history
  [cyan]/quit[/cyan]    — Exit
  [cyan]/help[/cyan]    — Show this help

Press [cyan]Ctrl+C[/cyan] or type [cyan]/quit[/cyan] to exit.
"""

app = typer.Typer(add_completion=False)


def _stream_chat(url: str, messages: list[dict], model: str) -> str:
    """Send messages to /v1/chat/completions, stream tokens to stdout, return full text."""
    payload = {"model": model, "messages": messages, "stream": True}
    full_response: list[str] = []

    console.print()
    console.print("[assistant]Assistant:[/assistant]")

    try:
        with httpx.Client(timeout=300) as client:
            with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        token = chunk["choices"][0]["delta"].get("content", "")
                        if token:
                            print(token, end="", flush=True)
                            full_response.append(token)
                    except (json.JSONDecodeError, KeyError):
                        continue

    except httpx.ConnectError:
        console.print(f"\n[error]Cannot connect to server at {url}. Is it running?[/error]")
        return ""
    except httpx.HTTPStatusError as exc:
        console.print(f"\n[error]Server error: {exc.response.status_code}[/error]")
        return ""

    print()
    return "".join(full_response)


@app.command()
def main(
    url: str = typer.Option("http://localhost:8080", "--url", "-u", help="GraphRAG server URL"),
    model: str = typer.Option("graphrag", "--model", "-m", help="Model name"),
) -> None:
    """Interactive CLI chat with your Paperless-ngx documents via GraphRAG."""
    console.print(Panel(
        "[bold]GraphRAG Document Chat[/bold]\n"
        "[system]Ask questions about your Paperless-ngx documents.[/system]\n"
        "Type [cyan]/help[/cyan] for commands.",
        expand=False,
    ))

    # Verify server is reachable
    try:
        with httpx.Client(timeout=5) as client:
            client.get(f"{url}/health").raise_for_status()
    except Exception:
        console.print(
            f"[error]Cannot reach server at {url}.[/error]\n"
            "Start it with: [cyan]uv run graphrag-server[/cyan]"
        )
        raise typer.Exit(1)

    messages: list[dict] = []

    while True:
        try:
            console.print()
            user_input = Prompt.ask("[user]You[/user]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[system]Goodbye.[/system]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "/q"):
            console.print("[system]Goodbye.[/system]")
            break

        if user_input.lower() in ("/help", "/?"):
            console.print(HELP_TEXT)
            continue

        if user_input.lower() == "/clear":
            messages.clear()
            console.print(Rule("[system]Conversation cleared[/system]"))
            continue

        messages.append({"role": "user", "content": user_input})
        response_text = _stream_chat(url, messages, model)
        if response_text:
            messages.append({"role": "assistant", "content": response_text})
