"""Build the sparse sampler and run on the controlled ring. Use --full to redraw all 20 paired reports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,subprocess as sp,sys,os
import stream,conditional
from sources import ring
base=Path(__file__).resolve().parent
with TemporaryDirectory() as tmp:
    w=Path(tmp);(w/'graphs').mkdir()
    stream.D=w;conditional.D=w
    sp.run(['g++','-std=c++17','-O3',base/'access_sparse.cpp','-o',w/'access'],check=True)
    for n in ([32,320,3200,32000] if '--full' in sys.argv else [32]):
        ring(w/'graphs',n)
        name='cycle'+str(n)
        for rep in range(5 if '--full' in sys.argv else 1):
            print(stream.job((name,'bcm',rep)))
            f='retained/'+name+'-bcm-'+str(rep)+'.json.gz'
            a,b=map(stream.load,[w/f,base/f])
            print('Identical counts to archive (toolchain dependent):',a['tables']==b['tables'])
    conditional.setup()
    print('Additional conditional demo only:',conditional.task(('cycle32',0,0)))

