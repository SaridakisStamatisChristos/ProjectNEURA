/* honesty.c plus costly, fallible and optional checking of answers. Free, certain checking gives honesty.c
   with verified memory exactly, and never checking gives it with answered memory.
   Villages of 16 agents, paired daily.
   Genome: 34 habits as in norms.c, then four 4x8 lexicon tables:
   need-speak, need-hear, site-speak, site-hear (hear tables unused when tied), then six deception habits:
   log odds of lying to a rival and to others, and four weights on the partner record,
   then five checking habits: log odds of checking an answer and four weights on the partner record. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#define N 16
#define B 34
#define W 128
#define L 6
#define O (B+W) /* first deception habit */
#define Q (O+L) /* first checking habit */
#define G (Q+5)
typedef struct {uint64_t s;} Rng;
static inline uint64_t next(Rng*r){uint64_t z=(r->s+=0x9E3779B97F4A7C15ull);z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;return z^(z>>31);}
static inline double uni(Rng*r){return (next(r)>>11)*0x1.0p-53;}
static double gauss(Rng*r){return sqrt(-2*log(1-uni(r)))*cos(6.283185307179586*uni(r));}
static void perm(Rng*r,int*p,int n){for(int i=0;i<n;i++)p[i]=i;for(int i=n-1;i>0;i--){int j=(int)(uni(r)*(i+1)),t=p[i];p[i]=p[j];p[j]=t;}}
/* Sample from softmax(z[0],z[step],...); optionally leave probabilities in p. */
static int pick(const double*z,int n,int step,double u,double*p){
    double m=-1e300,s=0,q[8];if(!p)p=q;for(int i=0;i<n;i++)if(z[i*step]>m)m=z[i*step];
    for(int i=0;i<n;i++)s+=p[i]=exp(z[i*step]-m);
    double c=0;int k=-1,last=0;for(int i=0;i<n;i++){p[i]/=s;if(p[i]>0)last=i;c+=p[i];if(k<0&&u<c)k=i;}return k<0?last:k;}
static void grad(double*t,int n,int step,int k,const double*p){for(int i=0;i<n;i++)t[i*step]+=(i==k)-p[i];}
typedef struct {int V,days,pool,memory,tied,shared,useful,lexcopy,mode,bins,lying,capacity,optional;double checkcost,error,cost,lr,obs,decay,rate,ema,beta,sd,lexsd;uint64_t seed;} Conf;
#define NOUT 14
/* mode: 0 free, 1 silent, 2 garbled marks. out: net, eligible, replied, after help, replied, after miss, replied, uninformed answered, right,
   answers to rivals, lies among them, answers to others, lies among them, answers checked. defect: 1 refuse, 2 always lie, 3 never lie, 4 never check, 5 always check */
void simulate(const Conf*c,const double*drain,const uint8_t*defect,double*reserve,double*last,double*rep,double*gen,double*trace,double*base,double*fit,double*out,double*curve){
    int A=c->V*N,nh=c->tied?0:32,sh=c->tied?0:32;Rng r={c->seed},rl={c->seed^0x5bd1e995ull},rk={c->seed^0x2545F491ull};int learn=c->lr>0;
    for(int t=0;t<c->days;t++){double*cv=curve+(long)t*c->bins/c->days*8;
        for(int v=0;v<c->V;v++){Rng q={next(&r)},ql={q.s^0x9E3779B9ull},qk={q.s^0x85EBCA6Bull};
            double*R=reserve+v*N*4,*la=last+v*N*N*2,*re=rep+v*N*N*2;const double*dr=drain+v*N*4;
            int peer[N],sites[4],known[N],need[N],when[N],sent[N],mark[N],resp[N],reply[N],word[N],act[N],win[N],pri[N],ans[N],right[N],checked[N];double net[N],p[8];
            for(int a=0;a<N;a+=c->pool){int o[N];perm(&q,o,c->pool);for(int k=0;k<c->pool;k+=2){peer[a+o[k]]=a+o[k+1];peer[a+o[k+1]]=a+o[k];}}
            perm(&q,sites,4);perm(&q,pri,N);
            if(learn)for(int k=0;k<N*W;k++)trace[v*N*W+k]*=c->decay;
            for(int i=0;i<N;i++){const double*g=gen+(v*N+i)*G;double*tr=trace+(v*N+i)*W;
                known[i]=uni(&q)<.4;need[i]=0;for(int k=1;k<4;k++)if(R[i*4+k]/dr[i*4+k]<R[i*4+need[i]]/dr[i*4+need[i]])need[i]=k;
                when[i]=pick(g+known[i]*5,5,1,uni(&q),0);if(c->mode==1)when[i]=4;sent[i]=when[i]<4;
                mark[i]=pick(g+B+need[i]*8,8,1,uni(&q),p);if(learn&&sent[i])grad(tr+need[i]*8,8,1,mark[i],p);
                if(c->mode==2)mark[i]=(int)(uni(&q)*8);}
            for(int i=0;i<N;i++){int s=peer[i];const double*g=gen+(v*N+i)*G;double*tr=trace+(v*N+i)*W,u=uni(&q),u1=uni(&q),u2=uni(&q),u3=uni(&q);
                reply[i]=4;resp[i]=0;word[i]=8;if(!sent[s])continue;
                double z[5];for(int k=0;k<5;k++)z[k]=k<=when[s]&&k<4?-INFINITY:g[10+when[s]*5+k];
                const double*f=la+(i*N+s)*2,*h=re+(i*N+s)*2;
                if(c->memory)z[4]+=f[0]*g[30]+f[1]*g[31]+h[0]*g[32]+h[1]*g[33];
                reply[i]=when[s]==3?4:pick(z,5,1,u,0);if(defect&&defect[v*N+i]==1)reply[i]=4;resp[i]=reply[i]<4;
                if(when[s]<3){double*o=out+(v*N+i)*NOUT;o[1]++;o[2]+=resp[i];cv[0]++;cv[1]+=resp[i];if(f[0]>0){o[3]++;o[4]+=resp[i];}if(f[1]>0){o[5]++;o[6]+=resp[i];}}
                if(!resp[i])continue;
                int m=mark[s],n=pick(g+B+nh+m,4,8,u1,p);if(learn)grad(tr+nh+m,4,8,n,p);
                int loc=sites[n],rival=n==need[i],lie=0;
                if(c->lying){const double*d=g+O;double y=d[rival?0:1];if(c->memory)y+=f[0]*d[2]+f[1]*d[3]+h[0]*d[4]+h[1]*d[5];
                    double ul=uni(&ql);lie=ul<1/(1+exp(-y));if(defect&&(defect[v*N+i]==2||defect[v*N+i]==3))lie=defect[v*N+i]==2;
                    if(lie)loc=(loc+1+(int)(uni(&ql)*3))%4;}
                double*e=out+(v*N+i)*NOUT+(rival?9:11);e[0]++;e[1]+=lie;cv[6]+=lie;
                word[i]=pick(g+B+64+loc*8,8,1,u2,p);if(learn)grad(tr+64+loc*8,8,1,word[i],p);
                if(c->mode==2)word[i]=(int)(u3*8);}
            int load[4]={0};
            for(int i=0;i<N;i++){int s=peer[i];const double*g=gen+(v*N+i)*G;double u=uni(&q);checked[i]=0;ans[i]=sent[i]&&resp[s];int guess=(int)(u*4);
                if(ans[i]){guess=pick(g+B+64+sh+word[s],4,8,u,p);if(learn&&!known[i])grad(trace+(v*N+i)*W+64+sh+word[s],4,8,guess,p);else if(learn){double*w=gen+(v*N+i)*G+B+64+sh+word[s];for(int k=0;k<4;k++)w[k*8]+=c->obs*((k==sites[need[i]])-p[k]);}}
                act[i]=known[i]?sites[need[i]]:guess;right[i]=act[i]==sites[need[i]];win[i]=0;
                if(ans[i]&&!known[i]){double*o=out+(v*N+i)*NOUT;o[7]++;o[8]+=right[i];cv[2]++;cv[3]+=right[i];}
                if(sent[i]&&when[i]<3){double*f=la+(i*N+s)*2,*h=re+(i*N+s)*2;int good=ans[i];
                    if(ans[i]&&c->useful){double uc=uni(&qk),ue=uni(&qk);checked[i]=1;
                        if(c->optional){double y=g[Q];if(c->memory)y+=f[0]*g[Q+1]+f[1]*g[Q+2]+h[0]*g[Q+3]+h[1]*g[Q+4];checked[i]=uc<1/(1+exp(-y));}
                        if(defect&&defect[v*N+i]>3)checked[i]=defect[v*N+i]==5;
                        if(checked[i]){good=(guess==sites[need[i]])^(ue<c->error);out[(v*N+i)*NOUT+13]++;cv[7]++;}}
                    f[0]=good;f[1]=1-f[0];for(int k=0;k<2;k++)h[k]+=.25*(f[k]-h[k]);}}
            for(int k=0;k<N;k++)for(int i=0;i<N;i++)if(pri[i]==k&&right[i]&&load[act[i]]<c->capacity){load[act[i]]++;win[i]=1;}
            for(int i=0;i<N;i++){int a=v*N+i;net[i]=win[i]-c->cost*(sent[i]+resp[i])-c->checkcost*checked[i];out[a*NOUT]+=net[i];cv[4]+=net[i];cv[5]++;fit[a]+=c->ema*(net[i]-fit[a]);
                for(int k=0;k<4;k++){R[i*4+k]-=dr[i*4+k];if(R[i*4+k]<0)R[i*4+k]=0;}R[i*4+need[i]]+=win[i];}
            if(learn)for(int i=0;i<N;i++){int a=v*N+i;double y=net[i]+(c->shared?net[peer[i]]:0),d=y-base[a*2+known[i]];base[a*2+known[i]]+=.03*d;
                double*w=gen+a*G+B,*tr=trace+a*W;for(int k=0;k<W;k++)w[k]+=c->lr*d*tr[k];}}
        if(c->rate>0&&t>=3/c->ema)for(int a=0;a<A;a++)if(uni(&r)<c->rate){int b=(a+1+(int)(uni(&r)*(A-1)))%A;
            if(uni(&r)<1/(1+exp(-c->beta*(fit[b]-fit[a])))){if(c->optional)for(int k=Q;k<G;k++)gen[a*G+k]=gen[b*G+k]+c->sd*gauss(&rk);
                if(c->lying)for(int k=O;k<Q;k++)gen[a*G+k]=gen[b*G+k]+c->sd*gauss(&rl);
                for(int k=0;k<(c->lexcopy?O:B);k++)gen[a*G+k]=gen[b*G+k]+(k<B?c->sd:c->lexsd)*gauss(&r);fit[a]=fit[b];memset(trace+a*W,0,W*sizeof*trace);base[a*2]=base[b*2];base[a*2+1]=base[b*2+1];}}}}
