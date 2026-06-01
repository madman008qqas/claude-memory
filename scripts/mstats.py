#!/usr/bin/env python3
"""
mstats — Quick memory statistics CLI.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msearch import print_stats

if __name__ == "__main__":
    print_stats()
