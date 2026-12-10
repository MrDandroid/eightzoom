/* Linux-only test shim. Faults apply to our disposable compressed staging
 * inode, or to an encoder (never a decoder or zstd --version). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int mode(const char *name) {
    const char *m = getenv("V7_TEST_IO_FAULT");
    return m && !strcmp(m, name);
}
static int staging(int fd) {
    char link[64], path[512];
    snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, path, sizeof(path)-1);
    if (n < 0) return 0;
    path[n] = 0;
    const char *p = strrchr(path, '/');
    return p && !strcmp(p, "/blueprint.zst.tmp");
}
static void hit(int fd) {
    const char *p = getenv("V7_TEST_IO_WITNESS");
    if (!p) return;
    int w = open(p, O_WRONLY|O_CREAT|O_EXCL, 0600);
    if (w >= 0) {
        (void)write(w, "hit\n", 4);
        /* Bypass the interposed close, including when testing close errors. */
        int (*real)(int) = dlsym(RTLD_NEXT, "close");
        (void)real(w);
    }
    (void)fd;
}
#define FAIL_WHEN(test,err) if (mode(test) && staging(fd)) {hit(fd);errno=err;return -1;}
int fallocate(int fd,int flags,off_t start,off_t len) {
    FAIL_WHEN("enospc",ENOSPC)
    FAIL_WHEN("no_preallocate",EOPNOTSUPP)
    int (*real)(int,int,off_t,off_t)=dlsym(RTLD_NEXT,"fallocate");
    return real(fd,flags,start,len);
}
int fallocate64(int fd,int flags,off64_t start,off64_t len) {
    FAIL_WHEN("enospc",ENOSPC)
    FAIL_WHEN("no_preallocate",EOPNOTSUPP)
    int (*real)(int,int,off64_t,off64_t)=dlsym(RTLD_NEXT,"fallocate64");
    return real(fd,flags,start,len);
}
int sync_file_range(int fd,off64_t start,off64_t len,unsigned int flags) {
    FAIL_WHEN("unsupported",ENOSYS)
    FAIL_WHEN("range_eio",EIO)
    int (*real)(int,off64_t,off64_t,unsigned int)=dlsym(RTLD_NEXT,"sync_file_range");
    return real(fd,start,len,flags);
}
int fsync(int fd) {
    FAIL_WHEN("fsync_eio",EIO)
    int (*real)(int)=dlsym(RTLD_NEXT,"fsync");
    if (mode("bad_readback") && staging(fd)) {
        hit(fd);
        char bad=0;
        ssize_t (*pw)(int,const void*,size_t,off_t)=dlsym(RTLD_NEXT,"pwrite");
        if (pw(fd,&bad,1,0)!=1) return -1;
    }
    return real(fd);
}
static atomic_uint shortened = 0;
static size_t adjust(int fd,size_t len) {
    if (mode("write_zero") && staging(fd)) {hit(fd);return 0;}
    if (mode("short") && len>17 && staging(fd) && atomic_fetch_add(&shortened,1)<4) {
        hit(fd);return 17;
    }
    return len;
}
ssize_t pwrite(int fd,const void *buf,size_t n,off_t off) {
    ssize_t (*real)(int,const void*,size_t,off_t) = dlsym(RTLD_NEXT,"pwrite");
    return real(fd,buf,adjust(fd,n),off);
}
ssize_t pwrite64(int fd,const void *buf,size_t n,off64_t off) {
    ssize_t (*real)(int,const void*,size_t,off64_t) = dlsym(RTLD_NEXT,"pwrite64");
    return real(fd,buf,adjust(fd,n),off);
}
int close(int fd) {
    int bad = mode("close_eio") && staging(fd);
    int (*real)(int)=dlsym(RTLD_NEXT,"close");
    if (bad) hit(fd);
    int res=real(fd);
    if (bad) {errno=EIO;return -1;}
    return res;
}
__attribute__((constructor)) static void fail_encoder(void) {
    if (!mode("encoder_exit")) return;
    char cmd[256];
    int fd=open("/proc/self/cmdline",O_RDONLY);
    if (fd<0) return;
    ssize_t n=read(fd,cmd,sizeof(cmd)-1);
    close(fd);
    if (n<1) return;
    cmd[n]=0;
    if (!strstr(cmd,"/zstd")) return;
    for (char *a=cmd+strlen(cmd)+1;a<cmd+n;a+=strlen(a)+1) {
        if (!strcmp(a,"-1")) {hit(-1);_exit(71);}
    }
}
