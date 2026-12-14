#ifndef GPL_SPECTRAL_CORE_H
#define GPL_SPECTRAL_CORE_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
#ifndef GPL_COMPLEX
#define GPL_COMPLEX gpl_complex
 typedef struct {double real, imag;} gpl_complex;
#endif
typedef struct {
    size_t nr;
    const uint32_t *ix,*rows,*ptr,*col;
    const double *w;
    const GPL_COMPLEX *ker;
} gpl_group;
/* F and O are frequency-major within columns, with nf frequencies.
   O initially zero. Scratch holds threads*tile complex values.
   All indices are zero-based. Only disjoint frequency tiles are written. */
static void gpl_mix(const GPL_COMPLEX *F, GPL_COMPLEX *O, size_t nf,
                    const gpl_group *G, size_t ng, int tile, int threads,
                    GPL_COMPLEX *scratch) {
    int nt=(int)((nf+(size_t)tile-1)/(size_t)tile);
    int it;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(it=0;it<nt;it++) {
        size_t lo=(size_t)it*tile, len=nf-lo;
        size_t g,r,z,k;
        GPL_COMPLEX *s=scratch+(size_t)omp_get_thread_num()*tile;
        if(len>(size_t)tile) len=(size_t)tile;
        for(g=0;g<ng;g++) {
            const gpl_group *q=G+g;
            const GPL_COMPLEX *h=q->ker+lo;
            for(r=0;r<q->nr;r++) {
                GPL_COMPLEX *o=O+(size_t)q->rows[r]*nf+lo;
                memset(s,0,len*sizeof(*s));
                for(z=q->ptr[r];z<q->ptr[r+1];z++) {
                    const GPL_COMPLEX *f=F+(size_t)q->ix[q->col[z]]*nf+lo;
                    double w=q->w[z];
                    for(k=0;k<len;k++) {
                        s[k].real+=w*f[k].real;
                        s[k].imag+=w*f[k].imag;
                    }
                }
                for(k=0;k<len;k++) {
                    double a=s[k].real,b=s[k].imag,c=h[k].real,d=h[k].imag;
                    o[k].real+=a*c-b*d;
                    o[k].imag+=a*d+b*c;
                }
            }
        }
    }
}
#endif
