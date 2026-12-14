/* MATLAB interleaved-complex MEX. Build with -R2018a, MSVC /O2 /openmp.
   No MATLAB API calls inside the OpenMP region. */
#include "mex.h"
#include <limits.h>
#include <math.h>
#define GPL_COMPLEX mxComplexDouble
#include "spectral_core.h"
static void need(int ok,const char *msg) { if(!ok) mexErrMsgIdAndTxt("GPL:spectral", "%s", msg); }
static const mxArray *field(const mxArray *a,const char *name) {
    const mxArray *x=mxGetField(a,0,name); need(x!=NULL,"Missing group field"); return x;
}
static const uint32_t *u32(const mxArray *a,size_t n) {
    need(mxIsUint32(a)&&!mxIsSparse(a)&&!mxIsComplex(a)&&mxGetNumberOfElements(a)==n,"Bad uint32 array");
    return (const uint32_t*)mxGetUint32s(a);
}
static int integer(const mxArray *a,int max) {
    double d;
    need(mxIsDouble(a)&&!mxIsComplex(a)&&!mxIsSparse(a)&&mxGetNumberOfElements(a)==1,"Expected scalar double");
    d=mxGetScalar(a); need(d>=1&&d<=max&&d==floor(d),"Scalar out of range"); return (int)d;
}
void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]) {
    size_t nf,na,ng,g,i,nc,nr,nn;
    int m,tile,threads;
    gpl_group *groups;
    GPL_COMPLEX *scratch,*O;
    const GPL_COMPLEX *F;
    need(nrhs==5&&nlhs==1,"Usage: O=gpl_spectral_mex(F,groups,m,tile,threads)");
    need(mxIsDouble(prhs[0])&&mxIsComplex(prhs[0])&&!mxIsSparse(prhs[0])&&mxGetNumberOfDimensions(prhs[0])==2,"F must be full complex double matrix");
    nf=mxGetM(prhs[0]); na=mxGetN(prhs[0]); F=mxGetComplexDoubles(prhs[0]);
    need(nf>0&&na>0&&nf<=INT_MAX,"Invalid F dimensions");
    need(mxIsCell(prhs[1]),"groups must be a cell array"); ng=mxGetNumberOfElements(prhs[1]);
    m=integer(prhs[2],INT_MAX); tile=integer(prhs[3],1048576); threads=integer(prhs[4],256);
    need((size_t)m<=SIZE_MAX/nf/sizeof(GPL_COMPLEX),"Output size overflow");
    groups=(gpl_group*)mxCalloc(ng,sizeof(*groups));
    for(g=0;g<ng;g++) {
        const mxArray *a=mxGetCell(prhs[1],g),*ix,*rows,*ptr,*col,*w,*ker;
        gpl_group *q=groups+g;
        need(a&&mxIsStruct(a)&&mxGetNumberOfElements(a)==1,"Invalid group");
        ix=field(a,"ix0"); rows=field(a,"rows0"); ptr=field(a,"ptr0"); col=field(a,"col0"); w=field(a,"w"); ker=field(a,"ker");
        nc=mxGetNumberOfElements(ix); nr=mxGetNumberOfElements(rows); nn=mxGetNumberOfElements(col);
        q->nr=nr; q->ix=u32(ix,nc); q->rows=u32(rows,nr); q->ptr=u32(ptr,nr+1); q->col=u32(col,nn);
        need(mxIsDouble(w)&&!mxIsComplex(w)&&!mxIsSparse(w)&&mxGetNumberOfElements(w)==nn,"Invalid weights"); q->w=mxGetDoubles(w);
        need(mxIsDouble(ker)&&mxIsComplex(ker)&&!mxIsSparse(ker)&&mxGetNumberOfElements(ker)==nf,"Invalid kernel"); q->ker=mxGetComplexDoubles(ker);
        need(q->ptr[0]==0&&q->ptr[nr]==nn,"Invalid CSR endpoints");
        for(i=0;i<nr;i++) need(q->rows[i]<(size_t)m&&q->ptr[i]<=q->ptr[i+1],"Invalid CSR row");
        for(i=0;i<nc;i++) need(q->ix[i]<na,"Invalid input column");
        for(i=0;i<nn;i++) need(q->col[i]<nc,"Invalid CSR column");
    }
    plhs[0]=mxCreateDoubleMatrix(nf,(size_t)m,mxCOMPLEX); O=mxGetComplexDoubles(plhs[0]);
    scratch=(GPL_COMPLEX*)mxCalloc((size_t)tile*threads,sizeof(*scratch));
    gpl_mix(F,O,nf,groups,ng,tile,threads,scratch);
    mxFree(scratch); mxFree(groups);
}
