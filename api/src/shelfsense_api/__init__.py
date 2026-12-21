"""ShelfSense HTTP API, which must never install training libraries."""

from importlib.metadata import version

__version__ = version("shelfsense-api")
