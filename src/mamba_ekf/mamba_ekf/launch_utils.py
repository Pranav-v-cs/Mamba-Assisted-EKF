"""Helpers shared by the launch files."""

from pathlib import Path


def resolve_scenario(share: Path, scenario: str) -> str:
    if not scenario:
        return ''
    path = Path(scenario)
    if not path.suffix:
        path = share / 'config' / 'scenarios' / f'{scenario}.yaml'
    if not path.is_file():
        raise FileNotFoundError(f'scenario not found: {path}')
    return str(path)
