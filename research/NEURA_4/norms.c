/* Villages of 16 agents using one population's frozen signaling networks.
   Social habits are copied from better-paid agents anywhere in the population. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#define N 16
#define H 256
#define P 34 /* when[2][5], reply[4][5], social[4] */
typedef struct {uint64_t s;} Rng;
static inline uint64_t next(Rng*r){uint64_t z=(r->s+=0x9E3779B97F4A7C15ull);z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;return z^(z>>31);}
static inline double uni(Rng*r){return (next(r)>>11)*0x1.0p-53;}
static double gauss(Rng*r){return sqrt(-2*log(1-uni(r)))*cos(6.283185307179586*uni(r));}
static void perm(Rng*r,int*p,int n){for(int i=0;i<n;i++)p[i]=i;for(int i=n-1;i>0;i--){int j=(int)(uni(r)*(i+1)),t=p[i];p[i]=p[j];p[j]=t;}}
static int pick(const double*z,int n,double u){
    double m=-1e300,s=0,p[9];for(int i=0;i<n;i++)if(z[i]>m)m=z[i];
    for(int i=0;i<n;i++)s+=p[i]=exp(z[i]-m);
    u*=s;double c=0;int last=0;for(int i=0;i<n;i++){if(p[i]>0)last=i;c+=p[i];if(u<c)return i;}return last;}
static inline int lookup(const double*c,int n,double u){int i=0;while(i<n-1&&u>=c[i])i++;return i;}
typedef struct {const float*S,*L,*site,*token,*speak,*move;const double*ask,*read,*drain,*askp,*wordp;} Net; /* askp, wordp: cumulative tables */

void speaker(const Net*n,int i,int loc,int code,double*z){
    float h[H],o[36]={0};const float*a=n->site+(i*4+loc)*H,*b=n->S+(size_t)(i*1024+code)*H,*w=n->speak+i*H*36;
    for(int k=0;k<H;k++)h[k]=tanhf(a[k]+.35f*b[k]);
    for(int k=0;k<H;k++)for(int j=0;j<36;j++)o[j]+=h[k]*w[k*36+j];
    for(int j=0;j<36;j++)z[j]=o[j];}
void hearer(const Net*n,int i,int scout,int need,int hist,const int*msg,double*z){
    float h[H]={0},o[4]={0};
    if(msg[0]<8){const float*l=n->L+(size_t)(i*1024+((scout*4+need)*8+msg[0])*2+hist%2)*H;for(int k=0;k<H;k++)h[k]=.35f*l[k];}
    for(int j=0;j<4;j++)if(msg[j]<8){const float*t=n->token+((i*4+j)*8+msg[j])*H;for(int k=0;k<H;k++)h[k]+=t[k];}
    for(int k=0;k<H;k++)h[k]=tanhf(h[k]);
    const float*w=n->move+i*H*4;for(int k=0;k<H;k++)for(int j=0;j<4;j++)o[j]+=h[k]*w[k*4+j];
    for(int j=0;j<4;j++)z[j]=o[j];}

void tables(const Net*n,double*ask,double*word){
    for(int k=0;k<N*4*9;k++){double s=0,m=-1e300;const double*z=n->ask+k*9;for(int j=0;j<9;j++)if(z[j]>m)m=z[j];for(int j=0;j<9;j++)ask[k*9+j]=s+=exp(z[j]-m);for(int j=0;j<9;j++)ask[k*9+j]/=s;}
    for(int i=0;i<N;i++)for(int c=0;c<1024;c++){double z[36];speaker(n,i,c>>8,c,z);double*w=word+(i*1024+c)*36;
        for(int p=0;p<4;p++){double s=0,m=-1e300;for(int j=0;j<9;j++)if(z[p*9+j]>m)m=z[p*9+j];for(int j=0;j<9;j++)w[p*9+j]=s+=exp(z[p*9+j]-m);for(int j=0;j<9;j++)w[p*9+j]/=s;}}}

/* mode 0 free, 1 silent. defect[a]=1 forces refusal. out per agent: net, eligible, replied,
   eligible/replied after help, eligible/replied after refusal, asked-uninformed, right-uninformed, correct after reply, replies received */
#define NOUT 11
void simulate(const Net*n,int V,int days,int pool,int blind,double cost,double rate,double ema,double beta,double sd,int mode,
    const uint8_t*defect,uint64_t seed,double*reserve,int*hist,int*epi,int*clock_,double*last,double*rep,double*pol,double*fit,double*out,double*curve,int bins){
    int A=V*N;Rng r={seed};
    for(int t=0;t<days;t++){
        double be=0,br=0;
        for(int v=0;v<V;v++){
            Rng q={next(&r)}; /* one stream per village-day */
            double*R=reserve+v*N*4,*la=last+v*N*N*2,*re=rep+v*N*N*2;int*hi=hist+v*N,*ep=epi+v*N*64*4;const double*po=pol+v*N*P;
            int peer[N],sites[4],known[N],need[N],when[N],sent[N],cnt[N][8],tot[N],reply[N],busy[N],resp[N],ans[N],msg[N][4],word[N][4],query[N],dom[N],act[N],win[N],pri[N];
            for(int a=0;a<N;a+=pool){int p[N];perm(&q,p,pool);for(int k=0;k<pool;k+=2){peer[a+p[k]]=a+p[k+1];peer[a+p[k+1]]=a+p[k];}}
            perm(&q,sites,4);perm(&q,pri,N);
            for(int i=0;i<N;i++){
                known[i]=uni(&q)<.4;need[i]=0;for(int k=1;k<4;k++)if(R[i*4+k]/n->drain[i*4+k]<R[i*4+need[i]]/n->drain[i*4+need[i]])need[i]=k;
                memset(cnt[i],0,sizeof cnt[i]);tot[i]=0;int prev=8;
                for(;;){int m=lookup(n->askp+((i*4+need[i])*9+prev)*9,9,uni(&q));if(m==8)break;cnt[i][m]++;tot[i]++;prev=m;if(uni(&q)<.2)break;}
                when[i]=pick(po+i*P+known[i]*5,5,uni(&q));if(mode==1)when[i]=4;
                sent[i]=when[i]<4&&tot[i]>0;}
            for(int i=0;i<N;i++){
                int c=peer[i];busy[i]=sent[c];resp[i]=0;reply[i]=4;query[i]=0;dom[i]=0;for(int j=0;j<4;j++)word[i][j]=8;
                double u=uni(&q),uq=uni(&q),uw[4];for(int j=0;j<4;j++)uw[j]=uni(&q);
                if(!busy[i])continue;
                double z[5];for(int k=0;k<5;k++)z[k]=k<=when[c]&&k<4?-INFINITY:po[i*P+10+when[c]*5+k];
                const double*f=la+(i*N+c)*2,*g=re+(i*N+c)*2;
                if(!blind)z[4]+=f[0]*po[i*P+30]+f[1]*po[i*P+31]+g[0]*po[i*P+32]+g[1]*po[i*P+33];
                reply[i]=when[c]==3?4:pick(z,5,u);if(defect&&defect[v*N+i])reply[i]=4;
                int elig=when[c]<3;double*o=out+(v*N+i)*NOUT;
                if(elig){o[1]++;o[2]+=reply[i]<4;be++;br+=reply[i]<4;if(f[0]>0){o[3]++;o[4]+=reply[i]<4;}if(f[1]>0){o[5]++;o[6]+=reply[i]<4;}}
                double x[8],lq[4]={0};for(int m=0;m<8;m++){x[m]=(double)cnt[c][m]/tot[c];if(cnt[c][m]>cnt[c][dom[i]])dom[i]=m;for(int k=0;k<4;k++)lq[k]+=x[m]*n->read[(i*8+m)*4+k];}
                resp[i]=reply[i]<4;if(!resp[i])continue;
                for(int e=0;e<64;e++){int*w=ep+(i*64+e)*4;if(w[3]&&w[0]==c)lq[w[2]]+=.35*x[w[1]];}
                query[i]=pick(lq,4,uq);int loc=sites[query[i]];
                const double*s=n->wordp+(size_t)(i*1024+((loc*N+c)*4+query[i])*4+hi[i])*36;
                for(int j=0;j<4;j++){word[i][j]=lookup(s+j*9,9,uw[j]);if(word[i][j]==8)break;}}
            int load[4]={0},right[N];
            for(int i=0;i<N;i++){int s=peer[i];ans[i]=sent[i]&&resp[s]&&word[s][0]<8;for(int j=0;j<4;j++)msg[i][j]=ans[i]?word[s][j]:8;
                double u=uni(&q),z[4]={0};if(known[i])act[i]=sites[need[i]];else{if(ans[i])hearer(n,i,s,need[i],hi[i],msg[i],z);act[i]=pick(z,4,u);}
                right[i]=act[i]==sites[need[i]];win[i]=0;}
            for(int k=0;k<N;k++)for(int i=0;i<N;i++)if(pri[i]==k&&right[i]&&load[act[i]]<3){load[act[i]]++;win[i]=1;}
            for(int i=0;i<N;i++){
                int s=peer[i],a=v*N+i;double net=win[i]-cost*(sent[i]+resp[i]),*o=out+a*NOUT;
                o[0]+=net;if(!known[i]){o[7]++;o[8]+=right[i];if(ans[i]){o[9]++;o[10]+=right[i];}}
                fit[a]+=ema*(net-fit[a]);
                if(sent[i]&&when[i]<3){double*f=la+(i*N+s)*2,*g=re+(i*N+s)*2;f[0]=ans[i];f[1]=!ans[i];g[0]+=.25*(f[0]-g[0]);g[1]+=.25*(f[1]-g[1]);}
                int*w=ep+(i*64+clock_[0]%64)*4;w[0]=s;w[1]=dom[i];w[2]=query[i];w[3]=resp[i]&&win[s]&&word[i][0]<8;
                for(int k=0;k<4;k++){R[i*4+k]-=n->drain[i*4+k];if(R[i*4+k]<0)R[i*4+k]=0;}R[i*4+need[i]]+=win[i];}
            for(int i=0;i<N;i++)hi[i]=(2*hi[i]+win[i])%4;}
        clock_[0]++;
        if(rate>0&&t>=3/ema)for(int a=0;a<A;a++)if(uni(&r)<rate){
            int b=(a+1+(int)(uni(&r)*(A-1)))%A;
            if(uni(&r)<1/(1+exp(-beta*(fit[b]-fit[a])))){for(int k=0;k<P;k++)pol[a*P+k]=pol[b*P+k]+sd*gauss(&r);fit[a]=fit[b];}}
        if(curve){curve[(long)t*bins/days*2]+=be;curve[(long)t*bins/days*2+1]+=br;}}}
