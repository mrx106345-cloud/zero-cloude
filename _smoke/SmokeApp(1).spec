# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [('c:/Users/user/Desktop/agent/zero_cloud_suite/samples/smoke_invoice.pdf', 'samples'), ('C:/Users/user/Desktop/agent/zero_cloud_suite/.venvs/lite/Lib/site-packages/pypdfium2/version.json', 'pypdfium2'), ('C:/Users/user/Desktop/agent/zero_cloud_suite/.venvs/lite/Lib/site-packages/pypdfium2_raw/pdfium.dll', 'pypdfium2_raw'), ('C:/Users/user/Desktop/agent/zero_cloud_suite/.venvs/lite/Lib/site-packages/pypdfium2_raw/version.json', 'pypdfium2_raw')]
binaries = []
hiddenimports = []
tmp_ret = collect_all('customtkinter')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['c:/Users/user/Desktop/agent/zero_cloud_suite/_smoke/smoke_frozen_app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SmokeApp',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='SmokeApp',
)
