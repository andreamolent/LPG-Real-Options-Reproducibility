#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <omp.h>
#include "fftw_compat.h"
/* Rate-first float64 arrays [Z,V,X,Y]; explicit bounded rate-slice file IO.
   FFT support classes and CSR weights exported from validated Python code. */
typedef struct {int nr,nc,nnz,*ptr,*idx;double *w;} CSR;
typedef struct {int nc,nr,*ix,*rows;CSR A;double *ker;} Group;
typedef struct {int lx,ly,hx,hy,px,py,na,ng,*active;size_t nf,np;Group *g;fftw_plan fw,bw;double *f,*o,*tmp,*pad;} Block;
typedef struct {int nb,m;Block *b;} Energy;
typedef struct {int v,z;double *vs,*zs;} Layer;
typedef struct {int N,life,nx,nv,interval,renew;double h,dx,p0,g0,infl,ap,ag,tx;double *km,*K,*KR,*m0,*m1,*x;Layer *layer;CSR *D;Energy E[2];} Model;
typedef struct {int n,v,z,fd;size_t slice,bytes;double *data;} Value;
static Model M;static int disk=0,cache_n=4;static const char *scratch=".";static size_t live=0,peak=0;static unsigned long long calls=0,reads=0,writes=0;static double *raw;static double *source0,*source1,*srcinput;static int source_date=-1;static const char *renew_out=NULL;static double query_p=0.,query_g=0.;static int probe=0,bench_date=-1,checkpoint_every=6,pause_at=-1;static const char *checkpoint=NULL,*resume_path=NULL;static uint64_t model_id;
static void fail(const char *s){fprintf(stderr,"ERROR: %s (%s)\n",s,strerror(errno));exit(1);}
static void need(int yes,const char *s){if(!yes){errno=0;fail(s);}}
static size_t mul(size_t a,size_t b){need(!b||a<=SIZE_MAX/b,"size overflow");return a*b;}
static void *mem(size_t n,size_t s){void*p=calloc(n?n:1,s);if(!p)fail("calloc");return p;}
static void get(FILE*f,void*p,size_t n,size_t s){need(fread(p,s,n,f)==n,"truncated model");}
static int geti(FILE*f){int32_t q;get(f,&q,1,4);return q;}
static double getd(FILE*f){double q;get(f,&q,1,8);return q;}
static int *ints(FILE*f,int n){need(n>=0,"negative int count");int*p=mem(n,4);get(f,p,n,4);return p;}
static double *dbls(FILE*f,size_t n){double*p=mem(n,8);get(f,p,n,8);return p;}
static void csr(FILE*f,CSR*A,int nr,int nc,int nnz){need(nr>0&&nc>0&&nnz>=0,"CSR dimensions");A->nr=nr;A->nc=nc;A->nnz=nnz;A->ptr=ints(f,nr+1);A->idx=ints(f,nnz);A->w=dbls(f,nnz);need(A->ptr[0]==0&&A->ptr[nr]==nnz,"CSR pointers");for(int i=0;i<nr;i++)need(A->ptr[i]<=A->ptr[i+1],"CSR order");for(int k=0;k<nnz;k++)need(A->idx[k]>=0&&A->idx[k]<nc&&isfinite(A->w[k])&&A->w[k]>=0,"CSR entry");}
static void load(const char*path){FILE*f=fopen(path,"rb");if(!f)fail("open model");char magic[8];get(f,magic,8,1);need(!memcmp(magic,"GPLC0001",8),"model format");uint32_t endian=1;need(*(unsigned char*)&endian==1&&sizeof(int)==4&&sizeof(double)==8,"little endian binary64 required");M.N=geti(f);M.life=geti(f);M.nx=geti(f);M.nv=geti(f);M.interval=geti(f);M.renew=geti(f);need(M.N>0&&M.life>0&&M.N<=2*M.life&&M.nx>0&&M.nv>0&&M.interval>0,"model dimensions");M.h=getd(f);M.dx=getd(f);M.p0=getd(f);M.g0=getd(f);M.infl=getd(f);M.ap=getd(f);M.ag=getd(f);M.tx=getd(f);M.km=dbls(f,M.N);M.K=dbls(f,M.N+1);M.KR=dbls(f,M.N+1);M.m0=dbls(f,M.N);M.m1=dbls(f,M.N);M.x=dbls(f,M.nx);
 M.layer=mem(M.N+1,sizeof(Layer));M.D=mem(M.N,sizeof(CSR));for(int n=0;n<=M.N;n++){Layer*l=&M.layer[n];l->v=geti(f);l->z=geti(f);need(l->v==(n?M.nv:1)&&l->z>0,"layer dims");l->vs=dbls(f,l->v);l->zs=dbls(f,l->z);}for(int n=0;n<M.N;n++){int nnz=geti(f);csr(f,&M.D[n],M.layer[n].z,M.layer[n+1].z,nnz);}
 for(int l=0;l<2;l++){Energy*e=&M.E[l];e->m=l?M.nv:1;e->nb=geti(f);need(e->nb>0,"block count");e->b=mem(e->nb,sizeof(Block));for(int j=0;j<e->nb;j++){Block*b=&e->b[j];b->lx=geti(f);b->ly=geti(f);b->hx=geti(f);b->hy=geti(f);b->px=geti(f);b->py=geti(f);b->na=geti(f);b->ng=geti(f);need(b->px>=M.nx+b->hx-b->lx&&b->py>=M.nx+b->hy-b->ly&&b->na>0&&b->ng>0&&b->lx<=0&&b->ly<=0&&b->hx>=0&&b->hy>=0,"block dims");b->nf=mul(b->px,b->py/2+1);b->np=mul(b->px,b->py);b->active=ints(f,b->na);for(int i=0;i<b->na;i++)need(b->active[i]>=0&&b->active[i]<M.nv,"active index");b->g=mem(b->ng,sizeof(Group));int maxc=0;for(int g=0;g<b->ng;g++){Group*q=&b->g[g];q->nc=geti(f);q->nr=geti(f);int nz=geti(f);q->ix=ints(f,q->nc);q->rows=ints(f,q->nr);for(int i=0;i<q->nc;i++)need(q->ix[i]>=0&&q->ix[i]<b->na,"group index");for(int i=0;i<q->nr;i++)need(q->rows[i]>=0&&q->rows[i]<e->m,"row index");csr(f,&q->A,q->nr,q->nc,nz);q->ker=dbls(f,2*b->nf);if(q->nc>maxc)maxc=q->nc;}
 b->f=mem(mul(2*b->nf,b->na),8);b->o=mem(mul(2*b->nf,e->m),8);b->tmp=mem(mul(2*b->nf,maxc),8);b->pad=mem(mul(b->np,omp_get_max_threads()),8);b->fw=fftw_plan_dft_r2c_2d(b->px,b->py,b->pad,(fftw_complex*)b->f,FFTW_ESTIMATE|FFTW_UNALIGNED);b->bw=fftw_plan_dft_c2r_2d(b->px,b->py,(fftw_complex*)b->o,b->pad,FFTW_ESTIMATE|FFTW_UNALIGNED);need(b->fw&&b->bw,"FFTW plan");}}
 need(fgetc(f)==EOF,"trailing model bytes");fclose(f);}
static void free_csr(CSR*a){free(a->ptr);free(a->idx);free(a->w);}
static void free_model(void){for(int n=0;n<=M.N;n++){free(M.layer[n].vs);free(M.layer[n].zs);if(n<M.N)free_csr(&M.D[n]);}free(M.layer);free(M.D);free(M.km);free(M.K);free(M.KR);free(M.m0);free(M.m1);free(M.x);for(int l=0;l<2;l++){Energy*e=&M.E[l];for(int j=0;j<e->nb;j++){Block*b=&e->b[j];for(int k=0;k<b->ng;k++){Group*g=&b->g[k];free(g->ix);free(g->rows);free_csr(&g->A);free(g->ker);}free(b->g);free(b->active);fftw_destroy_plan(b->fw);fftw_destroy_plan(b->bw);free(b->f);free(b->o);free(b->tmp);free(b->pad);}free(e->b);}}
static int clip(int k,int n){return k<0?0:k>=n?n-1:k;}
static size_t plane(void){return mul(M.nx,M.nx);}
static void energy(int n,const double*a,double*out){Energy*e=&M.E[n>0];int nx=M.nx;size_t pp=plane();memset(out,0,mul(e->m,pp)*8);for(int j=0;j<e->nb;j++){Block*b=&e->b[j];size_t nf=b->nf,n2=2*nf;int py=b->py,ax=nx+b->hx-b->lx,ay=nx+b->hy-b->ly;
 #pragma omp parallel for schedule(static)
 for(int i=0;i<b->na;i++){double *p=b->pad+(size_t)omp_get_thread_num()*b->np;const double*s=a+(size_t)b->active[i]*pp;memset(p,0,b->np*8);for(int x=0;x<ax;x++){int xx=clip(x+b->lx,nx);for(int y=0;y<ay;y++)p[(size_t)x*py+y]=s[(size_t)xx*nx+clip(y+b->ly,nx)];}fftw_execute_dft_r2c(b->fw,p,(fftw_complex*)(b->f+(size_t)i*n2));}
 memset(b->o,0,mul(e->m,n2)*8);
 for(int g=0;g<b->ng;g++){Group*q=&b->g[g];
 #pragma omp parallel for schedule(static)
 for(int i=0;i<q->nc;i++){const double*s=b->f+(size_t)q->ix[i]*n2;double*t=b->tmp+(size_t)i*n2;
 #pragma omp simd
 for(size_t k=0;k<nf;k++){double a0=s[2*k],a1=s[2*k+1],c=q->ker[2*k],d=q->ker[2*k+1];t[2*k]=a0*c-a1*d;t[2*k+1]=a0*d+a1*c;}}
 #pragma omp parallel for schedule(static)
 for(int i=0;i<q->nr;i++){double*t=b->o+(size_t)q->rows[i]*n2;for(int z=q->A.ptr[i];z<q->A.ptr[i+1];z++){const double*s=b->tmp+(size_t)q->A.idx[z]*n2;double w=q->A.w[z];
 #pragma omp simd
 for(size_t k=0;k<n2;k++)t[k]+=w*s[k];}}}
 #pragma omp parallel for schedule(static)
 for(int i=0;i<e->m;i++){double*p=b->pad+(size_t)omp_get_thread_num()*b->np;fftw_execute_dft_c2r(b->bw,(fftw_complex*)(b->o+(size_t)i*n2),p);double*t=out+(size_t)i*pp;double scale=1./b->np;for(int x=0;x<nx;x++)for(int y=0;y<nx;y++)t[(size_t)x*nx+y]+=scale*p[(size_t)x*py+y];}}}
static void io(int fd,void*p,size_t n,off_t off,int wr){char*b=p;while(n){size_t m=n>1073741824?1073741824:n;ssize_t r=wr?pwrite(fd,b,m,off):pread(fd,b,m,off);if(r<0&&errno==EINTR)continue;if(r<=0)fail(wr?"pwrite":"pread");b+=r;n-=r;off+=r;}}
static Value *val(int n){Value*v=mem(1,sizeof(Value));v->n=n;v->v=M.layer[n].v;v->z=M.layer[n].z;v->slice=mul(v->v,plane());v->bytes=mul(mul(v->slice,v->z),8);v->fd=-1;if(disk){char p[4096];need(snprintf(p,sizeof(p),"%s/gplc-XXXXXX",scratch)<(int)sizeof(p),"scratch path");v->fd=mkstemp(p);if(v->fd<0)fail("mkstemp");if(unlink(p))fail("unlink scratch");if(ftruncate(v->fd,(off_t)v->bytes))fail("ftruncate");}else v->data=mem(v->bytes/8,8);live+=v->bytes;if(live>peak)peak=live;return v;}
static void drop(Value*v){if(!v)return;live-=v->bytes;if(v->fd>=0)close(v->fd);free(v->data);free(v);}
static void readv(Value*v,int z,double*p){if(v->fd>=0){io(v->fd,p,v->slice*8,(off_t)z*v->slice*8,0);reads+=v->slice*8;}else memcpy(p,v->data+(size_t)z*v->slice,v->slice*8);}
static void writev(Value*v,int z,double*p){if(v->fd>=0){io(v->fd,p,v->slice*8,(off_t)z*v->slice*8,1);writes+=v->slice*8;}else memcpy(v->data+(size_t)z*v->slice,p,v->slice*8);}
static void build_source(int n){if(n==source_date)return;size_t pp=plane();for(size_t i=0;i<pp;i++)source0[i]=M.km[n]*raw[(size_t)n*pp+i]-M.m0[n];
 #pragma omp parallel for schedule(static)
 for(int v=0;v<M.nv;v++)for(size_t i=0;i<pp;i++)srcinput[(size_t)v*pp+i]=M.km[n]*raw[(size_t)(n+1)*pp+i]-M.m1[n];energy(n,srcinput,source1);source_date=n;}
/* Apply one discounted stochastic step and optionally the trapezoidal source.
   Capped OU and price clipping are exactly those in the exported operator. */
static Value *prop(int n,Value*v,int operate){need(v->n==n+1,"wrong value date");CSR*D=&M.D[n];Value*w=val(n);double*a=mem(v->slice,8),*out=mem(w->slice,8);int nc=disk?cache_n:0;double*buf=disk?mem(mul(v->slice,nc?nc:1),8):NULL;int*tag=mem(nc?nc:1,4);long*age=mem(nc?nc:1,sizeof(long));for(int i=0;i<nc;i++)tag[i]=-1;long tick=0;if(operate)build_source(n);
 for(int i=0;i<D->nr;i++){memset(a,0,v->slice*8);double rr=0;for(int k=D->ptr[i];k<D->ptr[i+1];k++){int z=D->idx[k];double wt=D->w[k];rr+=wt;const double*s;if(v->data)s=v->data+(size_t)z*v->slice;else{int c=0;if(nc){for(int j=0;j<nc;j++)if(tag[j]==z){c=j;goto found;}for(int j=1;j<nc;j++)if(age[j]<age[c])c=j;readv(v,z,buf+(size_t)c*v->slice);tag[c]=z;found:age[c]=++tick;}else readv(v,z,buf);s=buf+(size_t)c*v->slice;}
 #pragma omp parallel for simd schedule(static)
 for(size_t j=0;j<v->slice;j++)a[j]+=wt*s[j];}energy(n,a,out);if(operate){size_t pp=plane();
 #pragma omp parallel for simd schedule(static)
 for(size_t j=0;j<w->slice;j++)out[j]+=.5*M.h*(source0[j%pp]+rr*source1[j]);}int bad=0;
 #pragma omp parallel for reduction(|:bad) schedule(static)
 for(size_t j=0;j<w->slice;j++)bad|=!isfinite(out[j]);need(!bad,"nonfinite propagation");writev(w,i,out);}free(a);free(out);free(buf);free(tag);free(age);calls++;return w;}
static void positive(Value*v,double cost){double*p=mem(v->slice,8);for(int z=0;z<v->z;z++){readv(v,z,p);
 #pragma omp parallel for simd schedule(static)
 for(size_t j=0;j<v->slice;j++)p[j]=fmax(0.,p[j]-cost);writev(v,z,p);}free(p);}
static Value*step(int n,Value*v){Value*w=prop(n,v,1);drop(v);if(n%M.interval==0)positive(w,0.);return w;}
static void renewal_csv(Value*a,int n){if(!renew_out||n!=M.life)return;int v=0,z=0;for(int i=1;i<a->v;i++)if(fabs(M.layer[n].vs[i]-M.layer[0].vs[0])<fabs(M.layer[n].vs[v]-M.layer[0].vs[0]))v=i;for(int i=1;i<a->z;i++)if(fabs(M.layer[n].zs[i])<fabs(M.layer[n].zs[z]))z=i;double*p=mem(a->slice,8);readv(a,z,p);FILE*f=fopen(renew_out,"wx");if(!f)fail("renew output");fprintf(f,"i,j,x,y,v,z,renew_gap\n");for(int x=0;x<M.nx;x++)for(int y=0;y<M.nx;y++)fprintf(f,"%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",x,y,M.x[x],M.x[y],M.layer[n].vs[v],M.layer[n].zs[z],p[(size_t)v*plane()+(size_t)x*M.nx+y]-M.KR[n]);if(fclose(f))fail("renew write");free(p);}
static Value*renew_at(Value*a,int n){Value*j=val(n);if(M.renew){renewal_csv(a,n);double*p=mem(a->slice,8);for(int z=0;z<a->z;z++){readv(a,z,p);for(size_t i=0;i<a->slice;i++)p[i]=fmax(0.,p[i]-M.KR[n]);writev(j,z,p);}free(p);}return j;}
static void advance(Value**a,int*cursor,int target){if(*cursor<target){drop(*a);*a=val(M.N);*cursor=M.N;}while(*cursor>target){--*cursor;*a=step(*cursor,*a);}}
static void rootcsv(const char*file,const double*b,const double*w){FILE*f=fopen(file,"wx");if(!f)fail("root output exists or unavailable");fprintf(f,"i,j,x,y,immediate,wait,value,gap\n");for(int x=0;x<M.nx;x++)for(int y=0;y<M.nx;y++){size_t k=(size_t)x*M.nx+y;fprintf(f,"%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",x,y,M.x[x],M.x[y],b[k]-M.K[0],w[k],fmax(b[k]-M.K[0],w[k]),b[k]-M.K[0]-w[k]);}if(fclose(f))fail("root write");}
static double interp(const double*f,double x,double y){need(x>=M.x[0]&&x<=M.x[M.nx-1]&&y>=M.x[0]&&y<=M.x[M.nx-1],"query outside log-price grid");int i=0,j=0;while(i+1<M.nx-1&&M.x[i+1]<x)i++;while(j+1<M.nx-1&&M.x[j+1]<y)j++;double a=(x-M.x[i])/(M.x[i+1]-M.x[i]),b=(y-M.x[j])/(M.x[j+1]-M.x[j]);return (1-a)*((1-b)*f[(size_t)i*M.nx+j]+b*f[(size_t)i*M.nx+j+1])+a*((1-b)*f[(size_t)(i+1)*M.nx+j]+b*f[(size_t)(i+1)*M.nx+j+1]);}
static void combine(Value*w,Value*b,int n,const char*output){need(w->n==b->n&&w->slice==b->slice&&w->z==b->z,"combine dims");double*p=mem(w->slice,8),*q=mem(w->slice,8);for(int z=0;z<w->z;z++){readv(w,z,p);readv(b,z,q);if(n==0){need(z==0&&w->v==1&&w->z==1,"root shape");rootcsv(output,q,p);size_t i=(size_t)(M.nx/2)*M.nx+M.nx/2;printf("ROOT value=%.17g immediate=%.17g wait=%.17g gap=%.17g\n",fmax(q[i]-M.K[0],p[i]),q[i]-M.K[0],p[i],q[i]-M.K[0]-p[i]);if(query_p>0&&query_g>0){double x=log(query_p/M.p0),y=log(query_g/M.g0),bb=interp(q,x,y)-M.K[0],ww=interp(p,x,y);printf("QUERY net_p=%.17g net_g=%.17g value=%.17g immediate=%.17g wait=%.17g gap=%.17g\n",query_p,query_g,fmax(bb,ww),bb,ww,bb-ww);}}
 #pragma omp parallel for simd schedule(static)
 for(size_t i=0;i<w->slice;i++)p[i]=fmax(p[i],q[i]-M.K[n]);writev(w,z,p);}free(p);free(q);}
/* Optional atomic restart at the end of an outer date. Two tensors only.
   FNV-1a detects accidental mismatches; package SHA256 is checked separately. */
static uint64_t fingerprint(const char*path){FILE*f=fopen(path,"rb");if(!f)fail("fingerprint model");unsigned char*b=mem(1<<20,1);uint64_t x=UINT64_C(14695981039346656037);size_t n;while((n=fread(b,1,1<<20,f)))for(size_t i=0;i<n;i++){x^=b[i];x*=UINT64_C(1099511628211);}need(!ferror(f),"model fingerprint read");fclose(f);free(b);return x;}
static void put(FILE*f,const void*p,size_t n,size_t s){if(fwrite(p,s,n,f)!=n)fail("checkpoint write");}
static void put_value(FILE*f,Value*v){double*p=mem(v->slice,8);for(int z=0;z<v->z;z++){readv(v,z,p);put(f,p,v->slice,8);}free(p);}
static Value*get_value(FILE*f,int n){Value*v=val(n);double*p=mem(v->slice,8);for(int z=0;z<v->z;z++){get(f,p,v->slice,8);writev(v,z,p);}free(p);return v;}
static void save_checkpoint(const char*path,int n,int cursor,Value*f,Value*a){need(f->n==n&&a->n==cursor&&n>0,"checkpoint dates");char tmp[4096];need(snprintf(tmp,sizeof(tmp),"%s.tmp.XXXXXX",path)<(int)sizeof(tmp),"checkpoint path");int fd=mkstemp(tmp);if(fd<0)fail("checkpoint temp");FILE*out=fdopen(fd,"wb");if(!out)fail("checkpoint fdopen");put(out,"GPLCK001",8,1);uint64_t h[3]={model_id,calls,peak};int32_t d[2]={n,cursor};put(out,h,3,8);put(out,d,2,4);put_value(out,f);put_value(out,a);if(fflush(out)||fsync(fd)||fclose(out))fail("checkpoint flush");if(rename(tmp,path))fail("checkpoint rename");printf("CHECKPOINT date=%d alias_cursor=%d calls=%llu\n",n,cursor,calls);fflush(stdout);}
static int restore_checkpoint(const char*path,Value**f,Value**a,int*cursor){FILE*in=fopen(path,"rb");if(!in)fail("restore open");char magic[8];uint64_t h[3];int32_t d[2];get(in,magic,8,1);need(!memcmp(magic,"GPLCK001",8),"checkpoint version");get(in,h,3,8);get(in,d,2,4);need(h[0]==model_id&&d[0]>0&&d[0]<M.N&&d[1]>=d[0]&&d[1]<=M.N,"checkpoint mismatch");*f=get_value(in,d[0]);*a=get_value(in,d[1]);*cursor=d[1];need(fgetc(in)==EOF,"checkpoint trailing bytes");fclose(in);calls=h[1];if(peak<h[2])peak=h[2];printf("RESUME date=%d alias_cursor=%d calls=%llu\n",d[0],d[1],calls);return d[0]-1;}
static void finish(void){free(raw);free(source0);free(source1);free(srcinput);free_model();}
/* Numerical probe: compare C against archived Python operator on ONE rate slice.
   Formula is deliberately bounded, nonconstant and sensitive to price clipping. */
static void probe_energy(const char*path){size_t pp=plane();double *a=mem(mul(M.nv,pp),8),*o=mem(mul(M.nv,pp),8);for(int v=0;v<M.nv;v++)for(int x=0;x<M.nx;x++)for(int y=0;y<M.nx;y++)a[(size_t)v*pp+(size_t)x*M.nx+y]=1.+.01*v+sin(.13*x)+cos(.17*y);FILE*f=fopen(path,"wbx");if(!f)fail("probe output");for(int n=0;n<2;n++){double t=omp_get_wtime();energy(n,a,o);size_t len=mul(n?M.nv:1,pp);need(fwrite(o,8,len,f)==len,"probe write");printf("PROBE n=%d seconds=%.6f entries=%zu\n",n,omp_get_wtime()-t,len);}if(fclose(f))fail("probe close");free(a);free(o);}
static void benchmark_step(int n,const char*path){need(n>=0&&n<M.N,"benchmark date range");Value*v=val(n+1);double*p=mem(v->slice,8);size_t pp=plane();for(int z=0;z<v->z;z++){for(int k=0;k<v->v;k++)for(int x=0;x<M.nx;x++)for(int y=0;y<M.nx;y++)p[(size_t)k*pp+(size_t)x*M.nx+y]=10.+.02*k+.03*z+sin(.13*x)+cos(.17*y);writev(v,z,p);}free(p);double start=omp_get_wtime();Value*w=prop(n,v,1);double seconds=omp_get_wtime()-start;drop(v);p=mem(w->slice,8);double mn=INFINITY,mx=-INFINITY;long double sum=0;for(int z=0;z<w->z;z++){readv(w,z,p);for(size_t i=0;i<w->slice;i++){need(isfinite(p[i]),"nonfinite benchmark value");mn=fmin(mn,p[i]);mx=fmax(mx,p[i]);sum+=p[i];}}FILE*f=fopen(path,"wx");if(!f)fail("benchmark output");fprintf(f,"date,rate_rows,rate_cols,seconds,min,max,mean,peak_value_bytes,threads,read_bytes,write_bytes\n%d,%d,%d,%.9g,%.17g,%.17g,%.17Lg,%zu,%d,%llu,%llu\n",n,M.layer[n].z,M.layer[n+1].z,seconds,mn,mx,sum/(w->slice*w->z),peak,omp_get_max_threads(),reads,writes);if(fclose(f))fail("benchmark write");printf("STEP date=%d rows=%d seconds=%.6f min=%.12g max=%.12g\n",n,w->z,seconds,mn,mx);free(p);drop(w);}
int main(int argc,char**argv){if(argc<3){fprintf(stderr,"usage: %s model.bin root.csv [--disk SCRATCH] [--cache N] [--threads N] [--root-net P G] [--renew-out CSV] [--probe] [--benchmark-date N] [--checkpoint FILE] [--resume FILE] [--checkpoint-every N] [--pause-at N]\n",argv[0]);return 2;}for(int i=3;i<argc;i++){if(!strcmp(argv[i],"--disk")&&i+1<argc){disk=1;scratch=argv[++i];}else if(!strcmp(argv[i],"--cache")&&i+1<argc){cache_n=atoi(argv[++i]);need(cache_n>=0,"cache");}else if(!strcmp(argv[i],"--probe")){probe=1;}else if(!strcmp(argv[i],"--benchmark-date")&&i+1<argc){bench_date=atoi(argv[++i]);need(bench_date>=0,"benchmark date");}else if(!strcmp(argv[i],"--renew-out")&&i+1<argc){renew_out=argv[++i];}else if(!strcmp(argv[i],"--root-net")&&i+2<argc){query_p=strtod(argv[++i],NULL);query_g=strtod(argv[++i],NULL);need(query_p>0&&query_g>0,"root net prices");}else if(!strcmp(argv[i],"--checkpoint")&&i+1<argc){checkpoint=argv[++i];}else if(!strcmp(argv[i],"--resume")&&i+1<argc){resume_path=argv[++i];}else if(!strcmp(argv[i],"--checkpoint-every")&&i+1<argc){checkpoint_every=atoi(argv[++i]);need(checkpoint_every>0,"checkpoint interval");}else if(!strcmp(argv[i],"--pause-at")&&i+1<argc){pause_at=atoi(argv[++i]);need(pause_at>0,"pause date");}else if(!strcmp(argv[i],"--threads")&&i+1<argc){int t=atoi(argv[++i]);need(t>0,"threads");omp_set_num_threads(t);}else need(0,"unknown argument");}omp_set_dynamic(0);double start=omp_get_wtime();load(argv[1]);if(checkpoint||resume_path){model_id=fingerprint(argv[1]);if(checkpoint&&access(checkpoint,F_OK)==0)need(resume_path&&!strcmp(checkpoint,resume_path),"checkpoint already exists (resume explicitly)");}need(pause_at<0||(checkpoint&&pause_at<M.N),"pause needs checkpoint and valid date");if(probe){probe_energy(argv[2]);struct rusage r;getrusage(RUSAGE_SELF,&r);printf("PROBE_DONE rss_KiB=%ld\n",r.ru_maxrss);finish();return 0;}size_t pp=plane();raw=mem(mul(M.N+1,pp),8);source0=mem(pp,8);source1=mem(mul(M.nv,pp),8);srcinput=mem(mul(M.nv,pp),8);for(int n=0;n<=M.N;n++){double fac=exp(M.infl*M.h*n);for(int i=0;i<M.nx;i++)for(int j=0;j<M.nx;j++)raw[(size_t)n*pp+(size_t)i*M.nx+j]=fmax(0.,fac*(M.ap*M.p0*exp(M.x[i])-M.ag*M.g0*exp(M.x[j]))+M.tx);}
 if(bench_date>=0){benchmark_step(bench_date,argv[2]);struct rusage r;getrusage(RUSAGE_SELF,&r);printf("STEP_DONE rss_KiB=%ld\n",r.ru_maxrss);finish();return 0;}
 Value*a=NULL,*f=NULL;int cursor=M.N,first=M.N-1;if(resume_path)first=restore_checkpoint(resume_path,&f,&a,&cursor);else{a=val(M.N);f=val(M.N);}printf("START N=%d nx=%d nv=%d threads=%d disk=%d\n",M.N,M.nx,M.nv,omp_get_max_threads(),disk);fflush(stdout);for(int n=first;n>=0;n--){Value*w=prop(n,f,0);drop(f);f=w;if(n%M.interval==0){int u=n+M.life;Value*j;if(u>=M.N){advance(&a,&cursor,n);j=a;}else{if(M.renew)advance(&a,&cursor,u);j=renew_at(a,u);for(int k=u-1;k>=n;k--)j=step(k,j);}combine(f,j,n,argv[2]);if(u<M.N)drop(j);}printf("date=%d calls=%llu elapsed=%.3f\n",n,calls,omp_get_wtime()-start);fflush(stdout);if(checkpoint&&n>0&&(n%checkpoint_every==0||n==pause_at))save_checkpoint(checkpoint,n,cursor,f,a);if(n==pause_at){printf("PAUSED date=%d\n",n);drop(a);drop(f);finish();return 0;}}drop(a);drop(f);need(live==0,"value leak");struct rusage r;getrusage(RUSAGE_SELF,&r);printf("DONE calls=%llu seconds=%.6f peak_value_bytes=%zu read_bytes=%llu write_bytes=%llu rss_KiB=%ld\n",calls,omp_get_wtime()-start,peak,reads,writes,r.ru_maxrss);finish();return 0;}
