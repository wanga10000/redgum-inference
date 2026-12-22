"""Convert a verified legacy 1214 checkpoint into a native core and Engram file.

By default only inspect inputs and estimate space. With --write the source
stays intact. --consume-retired also releases verified extents of an explicitly
retired source. The journal and all inputs are needed to resume a conversion.
"""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat

from core import Core
from dense import Sources, verify_index
from inputs import GIB, atomic, check, reserve, sha
from native_table import COUNTS, PAGE, PageCodec, length, pack_rows, preamble, recover, unpack_buffer
from planner import rad_size
from reassemble import Codec, Layout, ROWS, identity, read, throttle
from recover import describe, range_path


def sync_dir(root):
    d=os.open(root,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def noreplace(part,dest):
    # Hard link and unlink give no-replace semantics across interruptions.
    if not dest.exists():
        os.link(part,dest)
        sync_dir(dest.parent)
    if part.exists():
        check(part.samefile(dest),'Unexpected published file')
        part.unlink()
        sync_dir(dest.parent)


def ensure_regular(path):
    st=path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid(),'Unexpected file '+path.name)
    return st


def release(fd,offset,n):
    # Only whole 4 KiB blocks fully owned by this chunk may be freed.
    check(offset%PAGE==0 and n>=PAGE and offset>=547713024 and
          offset+n<=os.fstat(fd).st_size,'Unsafe release extent')
    libc=ctypes.CDLL(None,use_errno=True)
    fn=libc.fallocate
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int64,ctypes.c_int64]
    if fn(fd,3,offset,n-n%PAGE)!=0:  # PUNCH_HOLE | KEEP_SIZE
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err))
    os.fdatasync(fd)


def persist(fd,offset,buf):
    check(os.pwrite(fd,buf,offset)==len(buf),'Short output write')
    os.fdatasync(fd)
    os.posix_fadvise(fd,offset,len(buf),os.POSIX_FADV_DONTNEED)
    return read(fd,len(buf),offset)


class Journal:
    def __init__(self,root,signature,initial):
        path=root/'migration.sqlite3'
        check(not path.is_symlink(),'Unsafe state path')
        if path.exists():
            ensure_regular(path)
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS chunk(kind TEXT, idx INTEGER, digest TEXT NOT NULL, '
                        'PRIMARY KEY (kind,idx))')
        if self.get('signature') is None:
            check(initial,'Original input changed before conversion')
            self.save('signature',signature)
            sync_dir(root)
        check(self.get('signature')==signature,'Different migration input, destination, flags or implementation')

    def get(self,key):
        row=self.db.execute('SELECT value FROM state WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self,key,value):
        with self.db:
            self.db.execute('INSERT INTO state VALUES (?,?)',(key,json.dumps(value,sort_keys=True)))

    def lookup(self,kind,i):
        row=self.db.execute('SELECT digest FROM chunk WHERE kind=? AND idx=?',(kind,i)).fetchone()
        return row[0] if row else None

    def commit(self,kind,i,digest):
        with self.db:
            self.db.execute('INSERT INTO chunk VALUES (?,?,?)',(kind,i,digest))

    def open(self,root,name):
        dest=root/name
        part=root/(name+'.partial')
        previous=self.get(name)
        if not previous:
            check(not dest.exists() and not part.is_symlink() and not dest.is_symlink(),'Output already present')
            if not part.exists():
                with part.open('xb') as f:
                    os.fsync(f.fileno())
            st=ensure_regular(part)
            check(st.st_size==0 and st.st_nlink==1,'Unexpected output data')
            sync_dir(root)
            previous=identity(part)[:2]
            self.save(name,previous)
        path=dest if dest.exists() else part
        st=ensure_regular(path)
        check(identity(path)[:2]==previous,'Destination replaced')
        check(st.st_nlink==1 or (st.st_nlink==2 and dest.exists() and part.exists() and
                                part.samefile(dest)),'Unexpected hard link')
        return path.open('r+b',buffering=0)


def initialize_table(db,out,packing):
    fd=out.fileno()
    pre=preamble(COUNTS,packing)
    if not db.get('table_header'):
        os.ftruncate(fd,PAGE+sum(length(n,packing) for n in COUNTS))
        check(persist(fd,0,pre)==pre,'Table preamble')
        db.save('table_header',sha(pre))
    check(read(fd,PAGE,0)==pre,'Table header changed')


def table(args,layout,codec,db,out,proof):
    fd=out.fileno()
    initialize_table(db,out,args.packing)
    base=PAGE
    fast=PageCodec(args.codec) if args.packing==15 and args.codec else None
    idx=0
    for layer,total in enumerate(COUNTS):
        number=47+layer
        record=proof[number]
        check(record['rows']==ROWS and len(record['chunks'])==(total+ROWS-1)//ROWS,'Table proof size')
        run=describe(args.headers,number)[2][1]
        with range_path(args.cache,number,run).open('rb') as tail:
            for j,start in enumerate(range(0,total,ROWS)):
                throttle(args.sensor)
                reserve(args.output,4*GIB)
                row=start+(COUNTS[0] if layer else 0)
                n=min(total-start,ROWS)
                pos=base+length(start,args.packing)
                size=length(n,args.packing)
                expected=record['chunks'][j]
                old=db.lookup('table',idx)
                if old is None:
                    if fast and n==ROWS:
                        buf=fast.pack(layout,row,tail,start)
                    else:
                        codes,scales=recover(layout,codec,tail,row,start,n)
                        buf,=pack_rows(codes,scales,args.packing)
                    check(len(buf)==size,'Packed length')
                    chk=persist(fd,pos,buf)
                    del buf
                else:
                    check(old==expected,'Table proof changed')
                    chk=read(fd,size,pos)
                original=unpack_buffer(chk,n,args.packing,fast.buf if fast else None)
                check(sha(original)==expected,'Unpacked table hash')
                del original,chk
                if old is None:
                    db.commit('table',idx,expected)
                if args.consume_retired:
                    release(layout.fd,layout.table+row*512,n*512)
                idx+=1
                if j%128==0 or start+n==total:
                    print(f'Engram {number} verified {(start+n)/total:.1%}',flush=True)
        base+=length(total,args.packing)
    check(os.fstat(fd).st_size==base,'Unexpected table size')
    os.fsync(fd)


def experts(args,layout,plan,db,out):
    fd=out.fileno()
    reference=db.get('metadata')
    actual=plan.metadata(layout.fd,fd,write=reference is None)
    if reference is None:
        db.save('metadata',actual)
    else:
        check(actual==reference,'Core metadata changed')
    blocks=list(plan.chunks())
    completed=db.db.execute("SELECT count(*) FROM chunk WHERE kind='expert'").fetchone()[0]
    check(completed<=len(blocks),'Unexpected expert progress')
    for i,block in enumerate(blocks):
        throttle(args.sensor)
        reserve(args.output,4*GIB)
        digest=db.lookup('expert',i)
        if digest is None:
            data=read(layout.fd,block.size,block.source)
            digest=sha(data)
            check(persist(fd,block.dest,data)==data,'Expert storage mismatch')
            os.posix_fadvise(layout.fd,block.source,block.size,os.POSIX_FADV_DONTNEED)
            del data
            db.commit('expert',i,digest)
        else:
            check(sha(read(fd,block.size,block.dest))==digest,'Restored expert digest')
        # Keep the original expert extent where space permits. Each released
        # chunk already has a synced, byte-checked copy and a durable digest.
        remaining=(len(blocks)-max(i+1,completed))*block.size
        if args.consume_retired and shutil.disk_usage(args.output).free < remaining+18*GIB:
            release(layout.fd,block.source,block.size)
        if (i+1)%96==0:
            print(f'Verified expert layers {(i+1)//96}/40',flush=True)
    check(plan.metadata(layout.fd,fd)==actual,'Core index changed')
    os.fsync(fd)


def run(args,source):
    root=args.output
    layout=Layout(source)
    plan=Core(layout)
    check(layout.table==547713024 and layout.header[1]==rad_size('REDGUM_MAIN_RAD_SIZE', 689200123608),'Wrong legacy revision')
    inputs=Sources(args.headers,args.cache)
    inputs.verified(args.verified)
    proof={i:json.loads((args.verified/f'shard-{i:02}.json').read_bytes()) for i in inputs.files}
    original=proof[2]['model']
    check(all(r['model']==original for r in proof.values()),'Mixed verification records')
    current=identity(args.model)
    check(current[:3]==original[:3],'Not the verified source file')
    table_size=PAGE+sum(length(n,args.packing) for n in COUNTS)
    total=plan.size+table_size+(root/'dense.rgd').stat().st_size
    check(total<475*GIB and table_size<196*GIB,'Storage budget')
    print(f'Native main {total/GIB:.5f} GiB, including {table_size/GIB:.5f} GiB Engram',flush=True)
    hashes=verify_index(root/'dense.rgd')
    if not (args.write or args.stage or args.consume_retired):
        check(current==original,'Plan requires the untouched source')
        return
    check(args.sensor is not None,'Provide --sensor for migration')
    throttle(args.sensor)
    if args.consume_retired:
        check(args.model.name.endswith('.rad.retiring'),
              'Stop the worker and explicitly retire the legacy checkpoint before reclaiming space')
        check(root.stat().st_dev==source_stat(args.model).st_dev,'Reclamation requires the same filesystem')
        check(os.statvfs(root).f_frsize==PAGE,'Requires 4 KiB blocks')
    elif args.stage:
        check(current==original,'Only stage before any source reclamation')
        check(root.stat().st_dev==source_stat(args.model).st_dev,'Staging on wrong filesystem')
    else:
        check(current==original,'Source changed')
        if not (root/'migration.sqlite3').exists():
            reserve(root,plan.size+table_size+8*GIB)
    signature=dict(source=original,output=identity(root)[:2],packing=args.packing,version=1,
                   reclaim=args.consume_retired or args.stage,header=sha(plan.header+plan.index),
                   proof=sha(json.dumps(proof,sort_keys=True).encode()),
                   dense=sha(json.dumps(hashes,sort_keys=True).encode()))
    db=Journal(root,signature,current==original)
    with db.open(root,'core.rgm') as core,db.open(root,'engram.rge') as tab:
        if args.stage:
            initialize_table(db,tab,args.packing)
            db.db.close()
            print('Prepared the sparse destination. The original is unchanged.',flush=True)
            return
        table(args,layout,Codec(args.codec),db,tab,proof)
        experts(args,layout,plan,db,core)
    for name in ['engram.rge','core.rgm']:
        noreplace(root/(name+'.partial'),root/name)
    atomic(root/'native.json',json.dumps(dict(complete=True,main_bytes=total,engram_bytes=table_size,
            packing=args.packing,core_bytes=plan.size,source_sha256={i:r['sha256'] for i,r in proof.items()},
            metadata=db.get('metadata'),chunks=list(db.db.execute('SELECT * FROM chunk ORDER BY kind,idx'))),
            indent=2).encode())
    sync_dir(root)
    db.db.close()
    print('Published native checkpoint locally',flush=True)


def source_stat(path):
    st=ensure_regular(path)
    check(st.st_nlink==1,'Unexpected source hard link')
    return st


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('headers','model','cache','codec','verified','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--sensor',type=Path)
    p.add_argument('--packing',type=int,choices=(0,15),default=15)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--stage',action='store_true',help='Prepare empty output files for later reclamation')
    group.add_argument('--write',action='store_true')
    group.add_argument('--consume-retired',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    check(args.output.is_dir() and not args.output.is_symlink(),'Use a dedicated output directory')
    lock=os.open(args.output,os.O_DIRECTORY)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    st=source_stat(args.model)
    with args.model.open('r+b' if args.consume_retired else 'rb') as source:
        check(os.path.samestat(st,os.fstat(source.fileno())),'Source changed while opening')
        fcntl.flock(source,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,source)
    os.close(lock)


if __name__=='__main__':
    main()
