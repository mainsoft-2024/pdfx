"""pdfx — a PDF triage & extraction toolkit built for agents, not humans.

See `pdfx.cli` for the full implementation and `pdfx --help` for usage.
"""
from .cli import __version__, main

__all__ = ["main", "__version__"]
