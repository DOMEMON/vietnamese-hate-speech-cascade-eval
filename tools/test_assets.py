"""Opt in to integration tests that read non-distributed data or cached models."""
import os
import unittest

requires_research_assets = unittest.skipUnless(
    os.environ.get("LRE_RESEARCH_ASSETS") == "1",
    "requires non-distributed research inputs; set LRE_RESEARCH_ASSETS=1 to verify them",
)
