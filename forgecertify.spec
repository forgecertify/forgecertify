# -*- mode: python ; coding: utf-8 -*-
#
# ForgeCertify — PyInstaller spec
#
# Produces a single-file standalone executable that includes:
#   - The forgecertify CLI and all subcommands
#   - The full test suite (91 test files + conftest)
#   - All 8 kernel adapters
#   - The HTML reporter
#   - Core Python dependencies (pytest, numpy, cryptography)
#
# Build:
#   pyinstaller forgecertify.spec --clean --noconfirm
#
# The resulting binary is at dist/forgecertify (or dist/forgecertify.exe on Windows).
# It is entirely self-contained — no Python installation required on the target machine.
#
# Kernel-specific optional libraries (manifold3d, pythonocc-core, cadquery, etc.)
# are NOT bundled — they must be installed separately by users who want to test
# against those kernels. The adapter system detects and reports missing libraries
# at runtime via ImportError with clear install instructions.

import sys
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

# ── Collect numpy and cryptography data ──────────────────────────────────────
numpy_datas, numpy_binaries, numpy_hiddenimports = collect_all('numpy')
crypto_datas, crypto_binaries, crypto_hiddenimports = collect_all('cryptography')
pytest_datas, pytest_binaries, pytest_hiddenimports = collect_all('pytest')

# ── Source data files ─────────────────────────────────────────────────────────
# Suite test files and adapters must be included as data so pytest can discover them.
import os as _os
datas = [
    ('forgecertify/suite',    'forgecertify/suite'),
    ('forgecertify/adapters', 'forgecertify/adapters'),
    ('forgecertify/assets',   'forgecertify/assets'),
]
if _os.path.isdir('forgecertify/keys'):
    datas.append(('forgecertify/keys', 'forgecertify/keys'))
datas += numpy_datas + crypto_datas + pytest_datas

binaries = numpy_binaries + crypto_binaries + pytest_binaries

hiddenimports = [
    # forgecertify itself
    'forgecertify',
    'forgecertify.cli',
    'forgecertify.reporter',
    'forgecertify.adapters',
    'forgecertify.adapters.base',
    'forgecertify.adapters.forgekernel',
    'forgecertify.adapters.manifold3d',
    'forgecertify.adapters.ocp',
    'forgecertify.adapters.cadquery',
    'forgecertify.adapters.cgal',
    'forgecertify.adapters.freecad',
    'forgecertify.adapters.blender',
    'forgecertify.adapters.parasolid',
    # pytest internals needed for --collect-only and running
    'pytest',
    '_pytest',
    '_pytest.config',
    '_pytest.runner',
    '_pytest.python',
    '_pytest.terminal',
    'pytest_timeout',
    'pytest_jsonreport',
    'pytest_jsonreport.plugin',
    # standard library modules sometimes missed by analysis
    'importlib.metadata',
    'importlib.resources',
    'xml.etree.ElementTree',
    'email.mime.multipart',
    'email.mime.text',
]
hiddenimports += numpy_hiddenimports + crypto_hiddenimports + pytest_hiddenimports

# ── Analysis ──────────────────────────────────────────────────────────────────
a = Analysis(
    ['forgecertify/cli.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Kernel libs are optional — exclude to keep binary lean
        'manifold3d',
        'OCC',
        'OCC.Core',
        'cadquery',
        'freecad',
        'bpy',
        # Heavy scientific stack not needed in the runner itself
        'matplotlib',
        'scipy',
        'pandas',
        'PIL',
        'IPython',
        'jupyter',
        'notebook',
        'sklearn',
        'tensorflow',
        'torch',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='forgecertify',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,          # compress with UPX if available — reduces size ~30%
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,      # CLI tool — must be console mode
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,  # None = native arch of build machine
    codesign_identity=None,
    entitlements_file=None,
    icon='forgecertify/assets/icon.icns' if sys.platform == 'darwin' else ('forgecertify/assets/icon.ico' if sys.platform == 'win32' else 'forgecertify/assets/icon.png'),
)
