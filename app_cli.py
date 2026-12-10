"""Interactive CLI for ServiceMate (Variant V08: Appliance Repair & Shared Family Account)."""

from __future__ import annotations

import argparse
from rich.console import Console
from rich.panel import Panel

from src.db import init_db
from src.react_agent import ServiceMateAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ServiceMate interactive CLI.")
    parser.add_argument("--provider", default=None, help="groq | gemini | lmstudio | mock (defaults to .env)")
    parser.add_argument("--account", default="FAM-1001", help="Family account ID (FAM-1001 or FAM-1002)")
    parser.add_argument("--member", default="MEM-1001-A", help="Active family member ID (e.g., MEM-1001-A or MEM-1001-B)")
    parser.add_argument("--date", default="2026-11-15", help="Simulated session date YYYY-MM-DD")
    parser.add_argument("--session", default="cli_session_1", help="Session ID for state persistence")
    parser.add_argument("--reset-db", action="store_true", help="Reset and re-seed SQLite database")
    parser.add_argument("--show-trace", action="store_true", help="Print agent lifecycle trace & token counts each turn")
    args = parser.parse_args()

    init_db(reset=args.reset_db)
    agent = ServiceMateAgent(provider=args.provider)
    console = Console()

    console.print(
        Panel.fit(
            f"[bold cyan]ServiceMate (V08 - Appliance Repair)[/bold cyan]\n"
            f"Provider: [green]{agent.llm.provider}[/green] | Account: [yellow]{args.account}[/yellow] | "
            f"Member: [yellow]{args.member}[/yellow] | Date: [magenta]{args.date}[/magenta]\n"
            f"Type 'exit' or 'quit' to close (state & memory persist across restarts).",
            title="BITS AIMLCZG521",
        )
    )

    while True:
        try:
            user_text = console.input("\n[bold green]You > [/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            console.print("[dim]Session saved. Goodbye![/dim]")
            break

        res = agent.handle_turn(
            user_message=user_text,
            session_id=args.session,
            account_id=args.account,
            member_id=args.member,
            session_date=args.date,
            run_id="cli",
            experiment="interactive_cli",
        )
        console.print(f"[bold blue]ServiceMate >[/bold blue] {res.reply}")
        if args.show_trace:
            console.print(
                f"[dim]Pattern={res.pattern_used} | Tools={res.tools_called} | "
                f"Tokens(in={res.total_input_tokens}, out={res.total_output_tokens})[/dim]"
            )
            for s in res.lifecycle:
                console.print(f"  [dim]- {s.stage}: {s.detail} (in={s.input_tokens}, out={s.output_tokens})[/dim]")


if __name__ == "__main__":
    main()
