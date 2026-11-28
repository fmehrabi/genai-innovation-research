"""Create an isolated replay snapshot; does not execute research scripts."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('workspace',type=Path,help='New empty directory outside the repository')
    ap.add_argument('--raw',type=Path,help='Directory containing the downloaded raw-data folders')
    args=ap.parse_args();dest=args.workspace.resolve()
    if dest.exists() or ROOT in dest.parents or dest==ROOT:raise SystemExit('Choose a new directory outside the repository.')
    with (ROOT/'06_REPRODUCIBILITY/Release_SHA256_Manifest.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            p=ROOT/r['Path']
            if not p.is_file() or sha(p)!=r['SHA256']:raise SystemExit('Release hash mismatch: '+r['Path'])
    cfg=json.loads((ROOT/'06_REPRODUCIBILITY/Workspace_Layout.json').read_text(encoding='utf-8'))
    if args.raw:
        with (ROOT/'06_REPRODUCIBILITY/Raw_Data_Manifest.csv').open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                p=args.raw/r['Path']
                if not p.is_file() or sha(p)!=r['SHA256']:raise SystemExit('Raw hash mismatch: '+r['Path'])
    dest.mkdir(parents=True)
    log=[]
    for r in cfg['files']:
        p=dest/r['destination'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/r['source'],p)
        if p.suffix=='.py' and p.name.startswith(('Stage_3B_','Stage_3C_','Stage_3D_','Stage_3E_')):
            b=p.read_bytes();new=b
            for old,h in cfg['historical_to_release_hashes'].items():
                if old.encode() in new:
                    new=new.replace(old.encode(),h.encode());log.append({'file':r['destination'],'historical_expected_hash':old,'release_expected_hash':h})
            if new!=b:p.write_bytes(new)
    if args.raw:
        for r in cfg['raw']:
            p=dest/r['destination'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(args.raw/r['source'],p)
    # Models are deliberately absent from the draft. Add verified final models manually.
    (dest/'workspace_hash_adaptations.json').write_text(json.dumps(log,indent=2),encoding='utf-8')
    print('Snapshot prepared, not executed:',dest)
    if not args.raw:print('Raw simulation exports not staged.')
    print('Do not run successive stages over a single frozen snapshot. Use separate replay copies.')
if __name__=='__main__':main()
