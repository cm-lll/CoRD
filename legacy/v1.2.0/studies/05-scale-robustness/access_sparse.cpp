// Streaming five-node sampler. Two modes: simple (retained) and tree (interactive conditional).
#include <bits/stdc++.h>
using namespace std;
using U=uint64_t;
using Code=__uint128_t;
using Bits=array<U,3>;
using Key=array<unsigned char,21>;

struct Bin{Code key;U count;};
struct Table{
    vector<Bin> a=vector<Bin>(1<<12);
    size_t used=0;
    void add(Code key,U amount=1) {
        U h=(U(key)^U(key>>64))*11400714819323198485ull;
        size_t mask=a.size()-1,i=(h^(h>>32))&mask;
        while(a[i].count&&a[i].key!=key)i=(i+1)&mask;
        if(a[i].count){a[i].count+=amount;return;}
        a[i]={key,amount};
        if(++used*10>=7*a.size()){
            vector<Bin> b(2*a.size());b.swap(a);used=0;
            for(auto x:b)if(x.count)add(x.key,x.count);
        }
    }
};
Table exact;
vector<int> typ;
int node[6],T=1,R=1;
struct Row {
    vector<pair<int,unsigned char>> entries;
    int operator[](int v) const {
        auto it=lower_bound(entries.begin(),entries.end(),make_pair(v,(unsigned char)0));
        return it!=entries.end() && it->first==v ? it->second : 0;
    }
};
vector<Row> edge;
Key canonical(Code raw,int n){
    int a[6]={},t[6]={},e[6][6]={};
    for(int i=n-1;i>=0;i--){
        for(int j=i-1;j>=0;j--){e[i][j]=e[j][i]=raw%R;raw/=R;}
        t[i]=raw%T;raw/=T;a[i]=i;
    }
    assert(!raw);
    sort(a,a+n,[&](int x,int y){return t[x]==t[y]?x<y:t[x]<t[y];});
    Key out{};out.fill(255);
    // Only permute indices within a type.
    auto visit=[&](auto&& self,int j)->void{
        if(j==n){
            Key cur{};
            for(int i=0;i<n;i++)cur[i]=t[a[i]];
            int k=n;
            for(int i=0;i<n;i++)for(int l=i+1;l<n;l++)cur[k++]=e[a[i]][a[l]];
            if(cur<out)out=cur;
            return;
        }
        int p=j+1;
        while(p<n&&t[a[p]]==t[a[j]])p++;
        do{self(self,p);}while(next_permutation(a+j,a+p));
    };
    visit(visit,0);
    return out;
}

int N;
using Shape=array<uint16_t,12>;
struct Hash {
    size_t operator()(const Shape& s)const {
        U a,b,c;memcpy(&a,&s[0],8);memcpy(&b,&s[4],8);memcpy(&c,&s[8],8);
        return ((a*0x9e3779b97f4a7c15ull+b)*0x9e3779b97f4a7c15ull+c)*0x9e3779b97f4a7c15ull;
    }
};
// Only one relation in each memoized key. Different ways of sharing a node
// go to the same shape, even if no joint permutation maps one to the other.
unordered_map<unsigned,int> memo;
int ix[5][5];
int reduce_layer(unsigned type,int mask){
    unsigned key=(type<<10)|mask;
    auto it=memo.find(key);
    if(it!=memo.end())return it->second;
    int a[]={0,1,2,3,4},best=mask;
    while(next_permutation(a,a+5)){
        bool ok=true;
        for(int i=0;i<5;i++)if(((type>>(4*i))&15)!=((type>>(4*a[i]))&15)){ok=false;break;}
        if(!ok)continue;
        int v=0;
        for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)if(mask>>ix[i][j]&1)v|=1<<ix[a[i]][a[j]];
        best=min(best,v);
    }
    memo.emplace(key,best);return best;
}
Shape shape(){
    int a[5]; unsigned type=0;
    for(int i=0;i<5;i++){
        int j=i;
        while(j>0 && typ[node[i]]<typ[a[j-1]]){a[j]=a[j-1];--j;}
        a[j]=node[i];
    }
    for(int i=0;i<5;i++)type|=unsigned(typ[a[i]])<<(4*i);
    unsigned present=0; uint16_t masks[31]={};int k=0;
    for(int i=0;i<5;i++)for(int j=i+1;j<5;j++,k++){
        int r=edge[a[i]][a[j]];
        present|=1u<<r;masks[r]|=1<<k;
    }
    Shape s{};s[0]=type&65535;s[1]=type>>16;k=2;
    for(present&=~1u;present;present&=present-1){
        int r=__builtin_ctz(present);
        s[k++]=(r<<10)|reduce_layer(type,masks[r]);
    }
    return s;
}
struct Slot {
    U count=0,at=0; int id=-1;
    vector<pair<U,int>> want;
};
unordered_map<Shape,Slot,Hash> slots;
vector<Slot*> order;
Key output[48];int need;
U eligible=0,visits=0,tries=0;
Key joint(){
    Code z=0;
    for(int i=0;i<5;i++){
        z=z*T+typ[node[i]];
        for(int j=0;j<i;j++)z=z*R+edge[node[i]][node[j]];
    }
    return canonical(z,5);
}
inline void keep(Slot& s){
    s.at++;
    while(!s.want.empty() && s.at==s.want.back().first){
        output[s.want.back().second]=joint();--need;s.want.pop_back();
    }
}
// Exact uniform proposal for connected induced five-sets via labelled spanning trees.
vector<vector<int>> adj;
vector<Code> rootcdf;
vector<vector<U>> midcdf;
int tau[1024];
mt19937_64 rng;
inline U uni(U n){
    return uniform_int_distribution<U>(0,n-1)(rng);
}
int pick(const vector<U>& a){return upper_bound(a.begin(),a.end(),uni(a.back()))-a.begin();}
int pick(const vector<Code>& a) {
    Code n=a.back(),x;
    if(n<=numeric_limits<U>::max())x=uni(U(n));
    else {
        Code lo=(-n)%n;
        do{x=Code(rng())<<64;x|=rng();}while(x<lo);
        x%=n;
    }
    return upper_bound(a.begin(),a.end(),x)-a.begin();
}
int leaf(int x){return adj[x][uni(adj[x].size())];}
int branch(int x){return adj[x][pick(midcdf[x])];}
void prep(){
    Code total=0;
    adj.resize(N);midcdf.resize(N);rootcdf.reserve(3*N);
    for(int x=0;x<N;x++){
        auto& z=edge[x].entries;
        sort(z.begin(),z.end());
        for(auto [y,w]:z){
            if(!adj[x].empty() && adj[x].back()==y)throw invalid_argument("duplicate edge");
            adj[x].push_back(y);
        }
    }
    for(int x=0;x<N;x++){
        Code d=adj[x].size(),s=0;
        for(int y:adj[x]){s+=adj[y].size();midcdf[x].push_back(U(s));}
        for(Code mass:{5*d*d*d*d,60*d*d*s,60*s*s}){total+=mass;rootcdf.push_back(total);}
    }
    if(!total)throw invalid_argument("empty graph");
    for(int m=0;m<1024;m++)if(__builtin_popcount(m)==4){
        int seen=1;
        for(int k=0;k<4;k++)for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)
            if((m>>ix[i][j]&1) && (seen&((1<<i)|(1<<j))))seen|=(1<<i)|(1<<j);
        if(seen==31)for(int b=m;b<1024;b=(b+1)|m)tau[b]++;
    }
    assert(tau[1023]==125);
}
bool proposal(){
    ++tries;
    int t=pick(rootcdf),x=node[0]=t/3;
    if(t%3==0)for(int j=1;j<5;j++)node[j]=leaf(x);
    if(t%3==1){
        node[1]=leaf(x);node[2]=leaf(x);node[3]=branch(x);node[4]=leaf(node[3]);
    }
    if(t%3==2){
        node[1]=branch(x);node[2]=leaf(node[1]);node[3]=branch(x);node[4]=leaf(node[3]);
    }
    int mask=0; unsigned rel=0;
    for(int i=0;i<5;i++)for(int j=i+1;j<5;j++){
        if(node[i]==node[j])return false;
        int r=edge[node[i]][node[j]];
        if(r){mask|=1<<ix[i][j];rel|=1u<<r;}
    }
    ++visits;
    if(!(rel&(rel-1))||uni(tau[mask]))return false;
    ++eligible;return true;
}
long mem(){
    ifstream f("/proc/self/status");string s;
    while(getline(f,s))if(s.find("VmHWM:")==0)return stol(s.substr(6));
    return 0;
}
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    if(argc!=5)return 2;
    string mode=argv[1];ifstream f(argv[2]);
    int m;
    if(!(f>>N>>m)||N>10000000||N<5||m<1)return 2;
    typ.resize(N);edge.resize(N);
    for(int i=0;i<N;i++){if(!(f>>typ[i])||typ[i]<0||typ[i]>15)return 2;T=max(T,typ[i]+1);}
    unsigned mask=0;
    for(int i=0;i<m;i++){
        int a,b,r;if(!(f>>a>>b>>r)||a<0||a>=N||b<0||b>=N||a==b||r<=0||r>30)return 3;
        edge[a].entries.emplace_back(b,r);edge[b].entries.emplace_back(a,r);R=max(R,r+1);mask|=1u<<r;
    }
    if(!(mask&(mask-1)))return 4;
    int l=0;
    for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)ix[i][j]=ix[j][i]=l++;
    rng.seed(stoull(argv[3]));
    if(mode=="simple"){
        {
            prep();
            U q=stoull(argv[4]);
            while(eligible<q && tries<100000000ULL*((q+8191)/8192)){
                if(!proposal())continue;
                Code z=0;
                for(int i=0;i<5;i++){
                    z=z*T+typ[node[i]];
                    for(int j=0;j<i;j++)z=z*R+edge[node[i]][node[j]];
                }
                exact.add(z);
            }
        }map<Key,U> res;
        for(auto bin:exact.a)if(bin.count)res[canonical(bin.key,5)]+=bin.count;
        for(auto& [key,count]:res){
            for(int j=0;j<15;j++)cout<<int(key[j])<<" ";
            cout<<count<<'\n';
        }
        cout<<"END "<<visits<<" "<<eligible<<" "<<(mode=="simple"?tries:exact.used)<<" "<<mem()<<"\n";
        return 0;
    }
    U frame=stoull(argv[4]);
    if(mode=="tree"){
        prep();
        while(eligible<frame && tries<100000000)if(proposal())slots[shape()].count++;
        if(eligible<frame)return 4;
    }else return 2;
    for(auto& kv:slots){
        Slot& slot=kv.second; slot.id=order.size();order.push_back(&slot);
        for(auto x:kv.first)cout<<x<<" ";
        cout<<slot.count<<"\n";
    }
    cout<<"END "<<visits<<" "<<eligible<<" "<<tries<<" "<<mem()<<endl;
    if(!(cin>>need))return 5;
    int n=need;assert(n==48||n==0);
    U seed;cin>>seed;rng.seed(seed);
    for(int i=0;i<n;i++){
        int id;cin>>id;
        auto &s=*order.at(id);
        s.want.emplace_back(1+s.want.size(),i);
    }
    for(auto s:order)sort(s->want.rbegin(),s->want.rend());
    if(n){
        {
            while(need && tries<200000000)if(proposal()){
                auto it=slots.find(shape());
                if(it!=slots.end()&&!it->second.want.empty())keep(it->second);
            }
        }
    }
    for(int k=0;k<n&&!need;k++){
        for(int j=0;j<15;j++)cout<<int(output[k][j])<<" ";
        cout<<'\n';
    }
    cout<<"END "<<visits<<" "<<eligible<<" "<<tries<<" "<<mem()<<" "<<need<<endl;
}

