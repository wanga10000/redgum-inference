"""Check the reference profile without opening a GPU or loading weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def hardware(launch):
    need(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Expected x86-64 Linux')
    need(os.access('/usr/bin/numactl', os.X_OK), 'Install numactl')
    single = os.environ.get('WANGA_FUNC_9') == '1'  # Threadripper PRO 3995WX, NPS1
    if single:
        shared = Path('/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list')
        need(set(range(128)) <= os.sched_getaffinity(0) and shared.is_file()
             and shared.read_text().strip() == '0-3,64-67'
             and not Path('/sys/devices/system/node/node1').exists(),
             'WANGA_FUNC_9 expects 64 cores, four per L3, and one NUMA node')
    else:
        need(set(range(96)) <= os.sched_getaffinity(0), 'Reference CPU IDs 0–95 unavailable')
    for index in range(0 if single else 4):
        start = index*12
        cpus = Path(f'/sys/devices/system/node/node{index}/cpulist')
        need(cpus.is_file() and cpus.read_text().strip() == f'{start}-{start+11},{start+48}-{start+59}',
             f'NUMA node {index} differs from the reference placement. See docs/hardware.md')
    need(os.access('/dev/kfd', os.R_OK | os.W_OK), 'Check ROCm device permissions')
    agents = 0
    for properties in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
        try:
            agents += 'gfx_target_version 120001' in properties.read_text().splitlines()
        except PermissionError:
            pass  # A GPU hidden by the service's device policy.
    need(agents == 2,
         'Expected two gfx1201 GPUs in the KFD topology')
    cards = [p.parent for p in Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_total')
             if int(p.read_text()) >= 31*GIB and (p.parent/'vendor').read_text().strip() == '0x1002']
    need(len(cards) == 2, 'Expected two 32 GiB AMD GPUs')
    mem = {k: int(v.split()[0])*1024 for k, v in (line.split(':') for line in
           Path('/proc/meminfo').read_text().splitlines())}
    need(mem['MemTotal'] > 245*GIB, 'Reference profile requires 256 GB installed RAM')
    free = [int((p/'mem_info_vram_total').read_text()) - int((p/'mem_info_vram_used').read_text())
            for p in cards]
    print(f"Available RAM {mem['MemAvailable']/GIB:.2f} GiB, GPU memory " +
          ' and '.join(f'{n/GIB:.2f} GiB' for n in free))
    if launch:
        need(min(free) >= 31*GIB and mem['MemAvailable'] >= 240*GIB,
             'Insufficient headroom for another worker. See docs/hardware.md')
    sensor = Path('/sys/class/nvme/nvme0')
    need(any(0 < int(path.read_text()) < 110000 for path in sensor.glob('hwmon*/temp1_input')),
         'The worker requires a readable nvme0 temperature sensor')
    cache = ROOT/'build/cache'
    need(os.access(cache, os.W_OK), 'Expected writable build/cache')
    if not (cache/'dspark-1214-v1.packed').exists():
        need(shutil.disk_usage(cache).free >= 7*GIB, 'Reserve 7 GiB for the draft cache')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true', help='Also check available memory')
    parser.add_argument('--hardware-only', action='store_true')
    args = parser.parse_args()
    hardware(args.launch)
    if args.hardware_only:
        return
    model = Path(os.environ['REDGUM_MODEL'])
    draft = Path(os.environ['REDGUM_DRAFT'])
    device = model.stat().st_dev
    disk = Path(f'/sys/dev/block/{os.major(device)}:{os.minor(device)}').resolve()
    need('nvme0' in disk.parts, 'Cannot verify that nvme0 monitors the model disk. See docs/hardware.md')
    subprocess.run([ROOT/'build/bin/check_models', model, draft], check=True)
    metadata = json.loads((ROOT/'tools/conversion/1214.json').read_text())['metadata']
    for name in ('tokenizer.json', 'chat_template.jinja'):
        path = Path(os.environ['REDGUM_TOKENIZER'])/name
        with path.open('rb') as f:
            need(hashlib.file_digest(f, 'sha256').hexdigest() == metadata[name], f'Unexpected {name}')
    if os.environ.get('REDGUM_VISION'):
        sys.path.insert(0, str(ROOT/'server'))
        import vision_input
        vision_input.verify(os.environ['REDGUM_VISION'])
    print('Reference checks passed')


if __name__ == '__main__':
    main()
