"""Keep existing python -m agentic_testing commands working."""

from mutation_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
