#!/usr/bin/env python3
"""Direct lean runner using lean-interact, bypassing aii_ability server."""

import os
import sys
import json
import fcntl
from pathlib import Path

# Setup PATH for elan/lake
os.environ['PATH'] = '/root/.elan/bin:' + os.environ.get('PATH', '')

MATHLIB_LEAN_VERSION = "v4.14.0"
_config = None
_project_dir = None


def get_config():
    global _config, _project_dir
    if _config is not None:
        return _config

    from lean_interact import LeanREPLConfig, LeanServer, TempRequireProject, Command

    lock_path = Path("/tmp/lean_repl_build.lock")
    lock_path.touch(exist_ok=True)
    with open(lock_path) as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        project = TempRequireProject(lean_version=MATHLIB_LEAN_VERSION, require="mathlib")
        _project_dir = project.directory
        _config = LeanREPLConfig(project=project, verbose=False)

    return _config


def run_lean(code: str) -> dict:
    from lean_interact import LeanServer, Command, FileCommand

    config = get_config()
    server = LeanServer(config)
    try:
        # Use FileCommand for code with imports - write file into project dir
        has_imports = 'import ' in code

        if has_imports:
            # Write file into the project directory so lean can resolve paths
            lean_file = _project_dir / "proof_check.lean"
            lean_file.write_text(code)
            try:
                response = server.run(FileCommand(path=str(lean_file)))
            finally:
                lean_file.unlink(missing_ok=True)
        else:
            response = server.run(Command(cmd=code))

        errors, warnings, infos = [], [], []
        for msg in response.messages:
            severity = getattr(msg, 'severity', 'info')
            data = getattr(msg, 'data', str(msg))
            if severity == 'error':
                errors.append(data)
            elif severity == 'warning':
                warnings.append(data)
            else:
                infos.append(data)

        has_sorries = bool(response.sorries) if hasattr(response, 'sorries') else False

        sorry_goals = []
        if has_sorries:
            for i, sorry in enumerate(response.sorries):
                goal_info = {"sorry_index": i}
                if hasattr(sorry, 'proof_state'):
                    goal_info["proof_state"] = sorry.proof_state
                if hasattr(sorry, 'goal'):
                    goal_info["goal"] = sorry.goal
                elif hasattr(sorry, 'goals'):
                    goal_info["goal"] = sorry.goals
                sorry_goals.append(goal_info)

        verified = len(errors) == 0 and not has_sorries

        return {
            "success": True,
            "verified": verified,
            "has_sorries": has_sorries,
            "sorry_goals": sorry_goals,
            "errors": errors,
            "warnings": warnings,
            "infos": infos,
        }
    except Exception as e:
        return {
            "success": False,
            "verified": False,
            "has_sorries": False,
            "sorry_goals": [],
            "errors": [str(e)],
            "warnings": [],
            "infos": [],
        }
    finally:
        server.kill()


def main():
    if len(sys.argv) < 2 or sys.argv[1] == '-':
        code = sys.stdin.read()
    else:
        with open(sys.argv[1]) as f:
            code = f.read()

    result = run_lean(code)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result.get('verified') else 1)


if __name__ == '__main__':
    main()
