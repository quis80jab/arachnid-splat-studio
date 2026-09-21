import csv,datetime,io,json,subprocess
r={'authority':'One coordinator-authorized read-only follow-up identification query; no capture/retry/policy change', 'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
try:
 cmd=['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits']
 p=subprocess.run(cmd,capture_output=True,text=True,timeout=6)
 if len(p.stdout)>16384 or len(p.stderr)>16384:raise RuntimeError('Identification output bound exceeded')
 r.update(command=cmd,exit_code=p.returncode,raw_stdout=p.stdout,raw_stderr=p.stderr)
 r['rows']=[{'pid':row[0].strip(),'process_name':row[1].strip(),'used_memory':row[2].strip()} for row in csv.reader(io.StringIO(p.stdout)) if len(row)==3]
except Exception as e:r.update(error_type=type(e).__name__,error=str(e))
print(json.dumps(r,allow_nan=False))
