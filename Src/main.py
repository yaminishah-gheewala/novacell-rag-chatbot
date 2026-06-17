"""CLI REPL for the NovaCell RAG chatbot (FR-18, FR-19).

Usage:
    python main.py

Type a question and press Enter. Type `quit` (or Ctrl-D) to exit.
"""

from __future__ import annotations

import sys

from rag_chain import stream_answer

BANNER = """\
==========================================================
 NovaCell Customer-Care Assistant (CLI)
 Grounded in FAQ + resolved tickets + guides.
 Type your question, or 'quit' to exit.
==========================================================
"""


def main() -> None:
    print(BANNER)
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not question:
            continue
        if question.lower() in {"quit", "exit"}:  # FR-19
            print("Goodbye!")
            return

        print("bot > ", end="", flush=True)
        try:
            for token in stream_answer(question):  # FR-05: streamed output
                print(token, end="", flush=True)
            print("\n")
        except Exception as exc:  # surface config/API errors without crashing the REPL
            print(f"\n[error] {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
