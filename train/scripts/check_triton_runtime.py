"""Compile Triton's CUDA helper before launching expensive distributed workers."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile


def main():
    print(f"[runtime check] host={socket.gethostname()} python={sys.executable}", flush=True)
    compiler = os.environ.get('CC') or shutil.which('gcc') or shutil.which('clang')
    if not compiler:
        print('ERROR: C compiler missing. Install gcc/build-essential in every DLC container.',
              file=sys.stderr)
        return 1
    print(f"[runtime check] compiler={compiler}", flush=True)
    scheme = sysconfig.get_default_scheme()
    if scheme == 'posix_local':
        scheme = 'posix_prefix'
    include = Path(sysconfig.get_paths(scheme=scheme)['include'])
    print(f"[runtime check] Python headers={include} Python.h={(include / 'Python.h').is_file()}",
          flush=True)

    # Use the installed Triton's exact build command, bypassing any cached .so.
    # Running it in a child captures gcc stderr as one readable diagnostic block.
    code = '''
import sys
from pathlib import Path
from triton.backends.nvidia import driver
folder = Path(sys.argv[1])
src = folder / 'main.c'
src.write_text((Path(driver.__file__).parent / 'driver.c').read_text())
print('CUDA library dirs:', driver.library_dirs(), flush=True)
driver._build('cuda_utils', str(src), str(folder), driver.library_dirs(), driver.include_dir, driver.libraries)
'''
    with tempfile.TemporaryDirectory(prefix='gr00t-triton-check-') as folder:
        result = subprocess.run([sys.executable, '-c', code, folder],
                                capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end='', flush=True)
    if result.returncode:
        print('[runtime check] FAILED: compiler output follows', file=sys.stderr, flush=True)
        print(result.stderr, file=sys.stderr, flush=True)
        version = f'{sys.version_info.major}.{sys.version_info.minor}'
        if 'Python.h' in result.stderr or 'pyconfig.h' in result.stderr:
            print(f'Install matching Python headers in EVERY DLC container/image. '
                  f'For Ubuntu system Python {version}: '
                  f'apt-get update && apt-get install -y build-essential python{version}-dev',
                  file=sys.stderr)
        if 'cannot find -lcuda' in result.stderr:
            print('The linker needs libcuda.so pointing to the real mounted NVIDIA driver '
                  'libcuda.so.1. Check the -L directories above on this DLC node. '
                  'Do not use CUDA toolkit stubs as the runtime driver.', file=sys.stderr)
        return 1
    print('[runtime check] Triton cuda_utils compilation passed.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
