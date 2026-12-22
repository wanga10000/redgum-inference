"""Optional changes, each behind its own switch and all off by default."""
import os


def enabled(n):
    key = f'WANGA_FUNC_{n}'
    value = os.environ.get(key, '') or '0'
    if value not in ('0', '1'):
        raise ValueError(f'{key} must be 0 or 1')
    return value == '1'
