"""Administrative utilities. Never import these to process clinical signal contents."""
from pathlib import Path
import hashlib,json,shutil,urllib.request,time,zipfile

def checksum(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def capacity(path):
    total,used,free=shutil.disk_usage(path)
    return dict(total_bytes=total,used_bytes=used,free_bytes=free)

def verify_archive(path):
    """ZIP CRC scan, no extraction. Caller must authorize public dataset bytes."""
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            q=Path(item.filename)
            if q.is_absolute() or '..' in q.parts: raise ValueError('Unsafe archive member')
        bad=archive.testzip()
        return dict(entries=len(archive.infolist()),crc_valid=bad is None)

def download(url,destination,expected_sha256,approval_file,attempts=3):
    """Only exact approved public URL/destination/digest. Resume into .partial.

    Approval JSON must explicitly contain approved:true, url, destination and sha256.
    It must be created only after human approval. No credentialed sources supported.
    """
    from urllib.parse import urlparse
    u=urlparse(url)
    if u.scheme!='https' or u.hostname not in {'physionet.org','zenodo.org'} or u.username or u.password or u.query:
        raise ValueError('Official public HTTPS URL required; credentials/query disallowed')
    approval=json.loads(Path(approval_file).read_text())
    dest=Path(destination).resolve()
    if approval!={'approved':True,'url':url,'destination':str(dest),'sha256':expected_sha256}:
        raise PermissionError('Exact human-approved transfer specification required')
    if len(expected_sha256)!=64: raise ValueError('Verified source SHA256 required')
    if dest.exists():
        if checksum(dest)!=expected_sha256: raise FileExistsError('Preserve existing nonmatching destination')
        return {'status':'already_verified','downloaded_bytes':0}
    dest.parent.mkdir(parents=True,exist_ok=True)
    partial=dest.with_name(dest.name+'.partial');initial=partial.stat().st_size if partial.exists() else 0
    for trial in range(attempts):
        offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
        try:
            with urllib.request.urlopen(request,timeout=30) as response:
                final=urlparse(response.url)
                if final.hostname not in {'physionet.org','zenodo.org'}: raise ValueError('Unexpected redirect host')
                if offset and response.status==206 and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('Invalid resume response')
                mode='ab' if offset and response.status==206 else 'wb'
                with partial.open(mode) as target: shutil.copyfileobj(response,target,1024*1024)
            if checksum(partial)!=expected_sha256: raise ValueError('Checksum failed; partial preserved')
            partial.rename(dest)
            return {'status':'verified','downloaded_bytes':max(0,dest.stat().st_size-initial)}
        except (OSError,TimeoutError):
            if trial+1==attempts: raise
            time.sleep(min(2**trial,4))
    raise RuntimeError('Transfer did not complete')
