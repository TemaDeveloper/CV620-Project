"""Root-level pytest config.

Having this file in the repo root makes pytest put the root on ``sys.path``,
so the tests can ``import selfdriving`` without changing the path themselves.
"""
