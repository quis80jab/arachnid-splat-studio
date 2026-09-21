import csv,io,json,subprocess
from pathlib import Path
root=Path.home()/'work/lichtfeld-parity-toolchain'
r=subprocess.run(['tasklist','/fo','csv','/nh'],capture_output=True,text=True,timeout=10)
rows=list(csv.reader(io.StringIO(r.stdout)))
setup=[row[:4] for row in rows if row and row[0].lower() in ('vs_buildtools.exe','vs_setup_bootstrapper.exe','vs_installer.exe','setup.exe')]
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
print(json.dumps({'installerProcesses':setup,'installLockExists':(root/'msvc-install.lock').exists(),'compilerCount':len(list((root/'vs2022/VC/Tools/MSVC').glob('14.39.*/bin/Hostx64/x64/cl.exe'))),'vcvars':(root/'vs2022/VC/Auxiliary/Build/vcvars64.bat').exists(),'gpu':{'exit':gpu.returncode,'stdout':gpu.stdout},'backupFiles':[{'name':p.name,'bytes':p.stat().st_size} for p in (root/'windows-dll-debug/backups').iterdir()]},indent=2))
