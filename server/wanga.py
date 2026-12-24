"""Optional changes, each behind its own switch and all off by default."""
import os


def speed(n):
    return enabled(n, 'SPEED')


def enabled(n, kind='FUNC'):
    key = f'WANGA_{kind}_{n}'
    value = os.environ.get(key, '') or '0'
    if value not in ('0', '1'):
        raise ValueError(f'{key} must be 0 or 1')
    return value == '1'
