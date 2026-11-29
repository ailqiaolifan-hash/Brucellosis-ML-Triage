#!/usr/bin/env python3
"""Compatibility entry point for the completed supplementary analysis.

The earlier incomplete draft is archived under reference/archived_drafts.
"""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('additional_complete.py')), run_name='__main__')
