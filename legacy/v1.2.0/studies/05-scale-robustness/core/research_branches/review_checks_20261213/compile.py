from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
p=D.parents[1]/'results'/D.name
source=(D.parent/'smoothing_second_20261213/access.cpp').read_text()
text=source.replace('if(mode=="exact"){\n        scan<0>();', '''if(mode=="exact"||mode=="simple"){
        if(mode=="exact")scan<0>();
        else{
            prep();
            U q=stoull(argv[4]);
            while(eligible<q){
                if(!proposal())continue;
                Code z=0;
                for(int i=0;i<5;i++){
                    z=z*T+typ[node[i]];
                    for(int j=0;j<i;j++)z=z*R+edge[node[i]][node[j]];
                }
                exact.add(z);
            }
        }''').replace('<<exact.used<<','<<(mode=="simple"?tries:exact.used)<<')
assert 'exact.add(z);' in text and 'if(mode=="exact"||mode=="simple")' in text
(p/'access.cpp').write_text(text)
subprocess.run(['g++','-O3','-std=c++17',str(p/'access.cpp'),'-o',str(p/'access')],check=True)

