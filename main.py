#!/usr/bin/env python3
"""snookerlab 启动脚本：见 ``python main.py --help``。"""

from __future__ import annotations

import sys

from snookerlab.cli import main

if __name__ == "__main__":
    sys.exit(main())
