"""Bounded-space, resumable HTTP download with strict size and MD5 verification."""
import hashlib
from pathlib import Path
import re
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def verify_archive(path, size, md5):
    path=Path(path)
    if path.stat().st_size!=size:raise ValueError(f'Archive size mismatch: {path}')
    digest=hashlib.md5()
    with path.open('rb') as handle:
        while chunk:=handle.read(16*1024**2):digest.update(chunk)
    if digest.hexdigest()!=md5:
        raise ValueError(f'Archive MD5 mismatch: {path}. Keep it for diagnosis or rename it before retrying.')
    return path


def download_archive(url, destination, size, md5, reserve_bytes=8*1024**3,
                     attempts=5, timeout=45, opener=None, sleep=None, progress=print):
    """Resume .part files only after validating HTTP Content-Range.

    A new Kaggle session may delete /kaggle/temp: resume only applies while the
    partial file still exists. If a server ignores Range, restart from byte zero.
    Promote to the final name only after exact size and MD5 match.
    """
    if size<=0 or reserve_bytes<0 or attempts<1:raise ValueError('Invalid download budget')
    opener=opener or urlopen;sleep=sleep or time.sleep
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        verified=verify_archive(destination,size,md5)
        progress(f'Verified existing archive: {verified}');return verified
    part=destination.with_suffix(destination.suffix+'.part')
    if part.exists() and part.stat().st_size>size:raise ValueError('Partial archive exceeds expected size')
    if part.exists() and part.stat().st_size==size:
        verify_archive(part,size,md5);part.replace(destination);return destination
    failures=0
    while not part.exists() or part.stat().st_size<size:
        offset=part.stat().st_size if part.exists() else 0
        required=size-offset+reserve_bytes
        free=shutil.disk_usage(destination.parent).free
        if free<required:
            raise OSError(f'Insufficient free space: {free/1e9:.1f} GB available; {required/1e9:.1f} GB required including reserve. Nothing downloaded.')
        headers={'Accept-Encoding':'identity','User-Agent':'EmberWatch-WFTS-analysis/1'}
        if offset:headers['Range']=f'bytes={offset}-'
        request=Request(url,headers=headers)
        try:
            with opener(request,timeout=timeout) as response:
                status=response.status
                if response.headers.get('Content-Encoding','identity') not in ('identity',''):
                    raise ValueError('Compressed HTTP response cannot be safely resumed')
                if status==206:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match:raise ValueError('Missing or invalid Content-Range')
                    start,end,total=map(int,match.groups())
                    if start!=offset or total!=size or not start<=end<total:
                        raise ValueError('Content-Range does not match the requested archive segment')
                    expected=end-start+1;mode='ab' if offset else 'wb'
                elif status==200:
                    # Full responses to a range request cannot be appended.
                    expected=size;mode='wb'
                    if offset:
                        if free+offset<size+reserve_bytes:raise OSError('Server ignored Range; insufficient space for a safe restart')
                        progress('Server ignored Range: restarting this download from byte zero.')
                        offset=0
                else:raise ValueError(f'Unexpected HTTP status {status}')
                length=response.headers.get('Content-Length')
                if length is not None and int(length)!=expected:raise ValueError('Content-Length mismatch')
                received=0;next_notice=(offset//1_000_000_000+1)*1_000_000_000
                with part.open(mode) as target:
                    while chunk:=response.read(min(8*1024**2,expected-received+1)):
                        received+=len(chunk)
                        if received>expected:raise ValueError('Response exceeds declared archive segment')
                        target.write(chunk)
                        if offset+received>=next_notice:
                            progress(f'Downloaded {(offset+received)/1e9:.1f} / {size/1e9:.1f} GB')
                            next_notice=(offset+received)//1_000_000_000*1_000_000_000+1_000_000_000
                if received!=expected:raise ConnectionError(f'Truncated response: {received} of {expected} bytes')
        except HTTPError as exc:
            exc.close()
            if exc.code not in (408,429,500,502,503,504):
                raise RuntimeError(f'Download denied (HTTP {exc.code}). Check Kaggle Internet permissions and source access.') from exc
            failures+=1
            if failures>=attempts:raise RuntimeError('Download retries exhausted; partial file preserved') from exc
            progress(f'Transient HTTP {exc.code}; retrying from the saved partial file.')
            sleep(min(2**failures,10))
        except (URLError,TimeoutError,ConnectionError,OSError) as exc:
            # Disk/permission errors require intervention, not repeated network requests.
            if isinstance(exc,OSError) and getattr(exc,'errno',None) in (13,28):raise
            failures+=1
            if failures>=attempts:raise RuntimeError('Download unavailable; check Kaggle Internet. Partial file preserved for retry.') from exc
            progress('Download interrupted; retrying from the saved partial file.')
            sleep(min(2**failures,10))
    verify_archive(part,size,md5)
    part.replace(destination)
    progress(f'Verified original archive: {destination}')
    return destination
