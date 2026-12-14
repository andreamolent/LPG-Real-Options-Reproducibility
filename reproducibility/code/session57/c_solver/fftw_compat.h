/* Standard FFTW3 public ABI; fallback for containers with runtime library only. */
#if defined(__has_include)
# if __has_include(<fftw3.h>)
#  include <fftw3.h>
#  define GPL_HAVE_FFTW_HEADER 1
# endif
#endif
#ifndef GPL_HAVE_FFTW_HEADER
#include <stddef.h>
typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
void *fftw_malloc(size_t n);
void fftw_free(void *p);
fftw_plan fftw_plan_dft_r2c_2d(int,int,double*,fftw_complex*,unsigned);
fftw_plan fftw_plan_dft_c2r_2d(int,int,fftw_complex*,double*,unsigned);
void fftw_execute_dft_r2c(const fftw_plan,double*,fftw_complex*);
void fftw_execute_dft_c2r(const fftw_plan,fftw_complex*,double*);
void fftw_destroy_plan(fftw_plan);
#define FFTW_UNALIGNED (1U<<1)
#define FFTW_ESTIMATE (1U<<6)
#endif
