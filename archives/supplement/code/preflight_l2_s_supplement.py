#!/usr/bin/env python3
"""Non-training entry point for the L2 S-control supplement. --execute is forbidden."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
from train_l2_s_supplement import main, require


if __name__ == '__main__':
    require('--execute' not in sys.argv[1:], 'This entry point never executes training')
    raise SystemExit(main([*sys.argv[1:], '--preflight-only']))
