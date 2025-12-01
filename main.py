#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entry-point script for video reconstruction from shuffled frames.

This script wires together the modules in ``src/`` and sends all results
to the ``output/`` directory by default.
"""

import sys
from src.config import parse_args
from src.pipeline import run_pipeline

def main() -> int:
    """
    Entry point for the command-line tool.
    
    Steps
    -----
    1. Parse command-line arguments using :func:`parse_args` from ``src.config``.
    2. Build a configuration object describing input, output, and options.
    3. Run the reconstruction pipeline via :func:`run_pipeline` and return its exit code.
    
    Parameters
    ----------
    None
    
    Returns
    -------
    int
        Process exit status code (0 on success).
    """
    cfg = parse_args()
    return run_pipeline(cfg)

if __name__ == "__main__":
    sys.exit(main())
