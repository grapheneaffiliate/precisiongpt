"""Fetch public resources by immutable version, with local SHA-256 validation."""
from pathlib import Path
import hashlib, urllib.request, tarfile, shutil
GG='https://files.pythonhosted.org/packages/e4/b4/c8cd17629ced0b9644a71d399a91145aedef109c0333443bef015e45b704/llama_cpp_python-0.3.16.tar.gz'
files={
'llama.tar.gz':(GG,'34ed0f9bd9431af045bb63d9324ae620ad0536653740e9bb163a2e1fcb973be6')}
def verify(p,digest):
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(f'SHA-256 mismatch for {p}')
def main():
    Path('inputs').mkdir(exist_ok=True)
    for fname,(url,expected) in files.items():
        p=Path('inputs')/fname
        if not p.exists():
            temp=p.with_suffix('.partial')
            with urllib.request.urlopen(url,timeout=120) as stream, temp.open('wb') as f:
                shutil.copyfileobj(stream,f,1<<20)
            verify(temp,expected)
            temp.rename(p)
        verify(p,expected)
        print('verified',p)
    vendor=Path('vendor')
    if not (vendor/'ggml/CMakeLists.txt').exists():
        prefix='llama_cpp_python-0.3.16/vendor/llama.cpp/'
        with tarfile.open('inputs/llama.tar.gz','r:gz') as a:
            for m in a:
                if m.name.startswith(prefix+'ggml/') and m.isfile():
                    m.name=m.name.removeprefix(prefix)
                    a.extract(m,path=vendor,filter='data')
if __name__=='__main__':main()
