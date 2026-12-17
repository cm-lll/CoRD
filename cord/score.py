"""Score two empirical joint histograms in the project format. No truth required."""
import argparse,json,gzip
from pathlib import Path
from estimator import estimate
def read(name):
    p=Path(name)
    txt=gzip.decompress(p.read_bytes()).decode() if p.suffix=='.gz' else p.read_text()
    return {tuple(map(int,k.split(','))):v for k,v in json.loads(txt).items() if v!=0}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reference');parser.add_argument('generated')
    args=parser.parse_args()
    x,y=read(args.reference),read(args.generated)
    v=estimate(x,y)
    print(json.dumps({'B':v['B']['new'],'C':v['obs']['new'],'J':v['J'],
                   'matched':None if v['matched'] is None else v['matched']['new'],
                   'overlap':v['overlap'],'N':sum(x.values())},indent=2,allow_nan=False))

