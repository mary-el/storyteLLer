import argparse
import asyncio
import traceback
from datetime import datetime

from loguru import logger

from app import persistence
from app.graph import Storyteller
from app.startup import startup
from app.utils import print_message, split_thinking


async def process_single_message(storyteller: Storyteller, user_message: str, user_id: str) -> bool:
    """Display the turn result and report whether it succeeded."""
    result = await storyteller.tell_result(user_message, user_id)
    if result["type"] == "error":
        print(result["text"])
        return False

    thinking, visible = split_thinking(result["text"])
    if visible:
        print_message(visible)
    if thinking:
        logger.info(f"Thinking: {thinking}\n")
    if warning := result.get("save_warning"):
        print(warning)
    return True


async def handle_load(storyteller: Storyteller, user_id: str) -> bool:
    """Prompt user to pick a save and load it"""
    saves_dir = storyteller.saves_dir
    saves = persistence.list_saves(saves_dir) if saves_dir else []

    if not saves:
        print("\n[No saved worlds found.]\n")
        return False

    print("\n=== Saved Worlds ===")

    for i, save in enumerate(saves, 1):
        saved_dt = save["saved_at"]
        try:
            saved_dt = datetime.fromisoformat(save["saved_at"]).strftime("%b %d %H:%M")
        except ValueError:
            pass
        print(f"  {i}. {save['title']}  [phase: {save['phase']}, turn {save['turn']}, {saved_dt}]")
    print("  0. Cancel")

    while True:
        try:
            choice = input("Pick a number: ").strip()
            idx = int(choice)
        except ValueError:
            print("Please enter a number.")
            continue
        if idx == 0:
            return False
        if 1 <= idx <= len(saves):
            selected = saves[idx - 1]
            break
        print(f"Enter a number between 0 and {len(saves)}.")

    print(f"\nLoading \"{selected['title']}\"…")
    save_data = persistence.load_story(selected["path"])
    await storyteller.load(save_data, user_id, user_id)
    print(f"[Loaded. Continuing from phase={selected['phase']}, turn={selected['turn']}]\n")
    return True


async def interactive_conversation(storyteller: Storyteller, user_id: str) -> None:
    """
    Run an interactive conversation loop with the storyteller.
    """
    print("\n=== Interactive Storyteller ===")
    print("Type 'exit' or 'quit' to finish.")
    print("Type 'done' to approve or retry a world draft. During the story, 'done' exits.")
    print("Type '/load' to resume a saved world.\n")
    greeting = await storyteller.init(user_id)
    if greeting:
        print_message(greeting)

    retrying_done = False
    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            command = user_input.casefold()
            should_exit = command in {"exit", "quit", "q"}
            if command == "done" and not retrying_done:
                view = await storyteller.get_session_view(user_id)
                should_exit = view is None or not view.awaiting_feedback
            if should_exit:
                print("\nFinishing conversation...")
                break

            # Handle /load command
            if command == "/load":
                if await handle_load(storyteller, user_id):
                    retrying_done = False
                continue

            succeeded = await process_single_message(storyteller, user_input, user_id)
            retrying_done = command == "done" and not succeeded

        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Finishing conversation...")
            break
        except EOFError:
            print("\n\nEnd of input. Finishing conversation...")
            break
        except Exception:
            traceback.print_exc()


async def main(user_id: str = "1") -> None:
    """
    Main orchestration function for interactive storytelling.

    Args:
        user_id: The user ID for the session
    """
    startup()
    storyteller = Storyteller()

    # Run interactive conversation
    await interactive_conversation(storyteller, user_id)


def cli():
    """Command-line interface entry point."""
    parser = argparse.ArgumentParser(
        description="Interactive character generator CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.main
  python -m app.main --user-id user123
        """,
    )
    parser.add_argument(
        "--user-id", type=str, default="1", help="User ID for the session (default: '1')"
    )

    args = parser.parse_args()
    asyncio.run(main(user_id=args.user_id))


if __name__ == "__main__":
    cli()
