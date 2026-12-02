"""Allow running `python -m scrfd_edge`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
