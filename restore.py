"""Recover the encrypted experiment volumes. Requires Python 3.10+ and cryptography."""
from pathlib import Path,PurePosixPath
import argparse,base64,csv,hashlib,io,json,zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
ROOT=Path(__file__).resolve().parent

def check(flag,why):
    if not flag:
        raise ValueError(why)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def read_volume(name,key):
    root=ROOT/'sealed'/name
    manifest=json.loads((root/'manifest.json').read_bytes())
    check(manifest['volume']==name and manifest['key_id']==sha(key)[:16],'Incorrect key or volume')
    aes=AESGCM(key)
    stream=io.BytesIO()
    for i,part in enumerate(manifest['parts'],1):
        part_name=f'{i:04d}.bin'
        check(part_name==part['name'],'Unexpected order')
        ciphertext=(root/part_name).read_bytes()
        check(len(ciphertext)==part['bytes'] and sha(ciphertext)==part['sha256'],'Corrupt part '+part_name)
        aad=(name+'/'+part_name+'/'+manifest['zip_sha256']).encode('ascii')
        stream.write(aes.decrypt(ciphertext[:12],ciphertext[12:],aad))
    check(sha(stream.getbuffer())==manifest['zip_sha256'],'ZIP digest mismatch')
    return zipfile.ZipFile(stream),manifest['files']

def unpack(name,key,out=None):
    files,total=read_volume(name,key)
    with files:
        inventory=list(csv.DictReader(io.StringIO(files.read('BACKUP_FILES.csv').decode('utf8'))))
        check(len(inventory)==total and len(files.namelist())==total+1,'Incomplete volume')
        seen=set()
        for row in inventory:
            path=row['file']
            rel=PurePosixPath(path)
            check(path not in seen and not rel.is_absolute() and '..' not in rel.parts and
                  ':' not in path and '\\' not in path and rel.as_posix()==path,'Unsafe member')
            seen.add(path)
            data=files.read(path)
            check(len(data)==int(row['bytes']) and sha(data)==row['sha256'],'Bad member '+path)
            if out is not None:
                dest=out/rel
                check(dest.resolve().is_relative_to(out.resolve()),'Invalid target')
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as fh:
                    fh.write(data)
        if out is not None:
            with (out/('BACKUP_FILES_'+name+'.csv')).open('xb') as fh:
                fh.write(files.read('BACKUP_FILES.csv'))
    print(f'{name}  {total} files verified',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--key',type=Path,required=True,help='Path to the separate .key file')
    ap.add_argument('--volume',choices=['all','evidence','inputs'],default='all')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true',help='Verify without writing files')
    group.add_argument('--out',type=Path,help='A new, empty directory outside this checkout')
    args=ap.parse_args()
    key=base64.urlsafe_b64decode(args.key.read_bytes().strip())
    if args.out is not None:
        check(not args.out.resolve().is_relative_to(ROOT),'Use an output directory outside the repository')
        check(not args.out.exists(),'Choose a new output directory')
        args.out.mkdir(parents=True)
    for name in (['evidence','inputs'] if args.volume=='all' else [args.volume]):
        unpack(name,key,args.out)

if __name__=='__main__':
    try:
        main()
    except InvalidTag:
        raise SystemExit('Authentication failed. Check that the key and repository snapshot match.')

