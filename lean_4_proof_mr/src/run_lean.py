#!/usr/bin/env python3
"""Direct lean-interact runner - bypasses aii_ability server."""

import os
import sys
import json
import subprocess

# Add elan to PATH
os.environ['PATH'] = '/root/.elan/bin:' + os.environ.get('PATH', '')

from lean_interact import LeanREPLConfig, LeanServer, TempRequireProject, Command

MATHLIB_LEAN_VERSION = "v4.14.0"

def run_lean(code: str) -> dict:
    project = TempRequireProject(lean_version=MATHLIB_LEAN_VERSION, require="mathlib")
    config = LeanREPLConfig(project=project, verbose=False)
    server = LeanServer(config)

    try:
        result = server.run(Command(cmd=code))

        # Parse result
        messages = getattr(result, 'messages', []) or []
        errors = []
        warnings = []
        infos = []
        sorry_goals = []

        for msg in messages:
            severity = getattr(msg, 'severity', '')
            text = getattr(msg, 'text', str(msg))
            if severity == 'error':
                errors.append(text)
            elif severity == 'warning':
                warnings.append(text)
                if 'sorry' in text.lower():
                    pass
            elif severity == 'information':
                infos.append(text)

        # Check for sorries in goals
        env = getattr(result, 'env', None)
        has_sorries = any('sorry' in w.lower() for w in warnings)

        verified = len(errors) == 0 and not has_sorries

        return {
            "success": len(errors) == 0,
            "verified": verified,
            "has_sorries": has_sorries,
            "errors": errors,
            "warnings": warnings,
            "infos": infos,
            "raw": str(result)
        }
    finally:
        server.kill()


def main():
    if len(sys.argv) < 2:
        code = sys.stdin.read()
    elif sys.argv[1] == '-':
        code = sys.stdin.read()
    else:
        with open(sys.argv[1]) as f:
            code = f.read()

    result = run_lean(code)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['verified'] else 1)


if __name__ == '__main__':
    main()
