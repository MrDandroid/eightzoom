#ifndef EIGHTZOOM_V7_BENCH_ABI_H
#define EIGHTZOOM_V7_BENCH_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define V7_EXPORT __declspec(dllexport)
#define V7_CALL __cdecl
#else
#define V7_EXPORT __attribute__((visibility("default")))
#define V7_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum { V7_BENCH_ABI = 1, V7_PACKED_TABLE_LAYOUT = 1 };
#define V7_BENCH_REGRET_FLOOR (-INT32_C(310000000))

/* Fixed-width fields. Zero delta queries without writing; action indexes a
   regret cell. Pointers, ctx and operation spans are borrowed for one call.
   Modules may not retain them, unwind across this boundary, or start workers. */
typedef struct {
    uint64_t key;
    uint64_t tag;
    uint32_t action;
    int32_t delta;
} V7Op;

typedef struct {
    uint64_t offset;
    uint32_t actions;
    uint32_t with_avg;
} V7Hit;

typedef struct {
    uint64_t offset; /* UINT64_MAX on a miss */
    uint32_t actions;
    uint32_t with_avg;
} V7Answer;

typedef struct {
    const void *ctx;
    uint64_t capacity; /* slots in the lookup index */
    int32_t (V7_CALL *lookup)(const void *, uint64_t key, uint64_t tag, V7Hit *);
    int32_t (V7_CALL *entry)(const void *, uint64_t index, uint64_t *key, uint64_t *tag, V7Hit *);
    int32_t (V7_CALL *add)(const void *, uint64_t cell, int32_t delta);
    int32_t (V7_CALL *read_cell)(const void *, uint64_t cell, int32_t *value);
    int32_t (V7_CALL *cas)(const void *, uint64_t cell, int32_t *expected, int32_t desired);
} V7Api;

/* lookup/entry return 1 for a hit, 0 for a miss/empty slot, negative on error.
   read_cell/add return 0 on success. A successful CAS returns 1; on a failed
   comparison CAS returns 0 and writes the observed value into *expected. */
typedef int32_t (V7_CALL *V7Run)(const V7Api *, const V7Op *, V7Answer *, size_t);

typedef struct {
    uint32_t abi;
    uint32_t size;
    uint32_t api_size;
    uint32_t op_size;
    uint32_t answer_size;
    uint32_t hit_size;
    uint32_t table_layout;
    uint32_t reserved; /* zero */
    char name[64]; /* NUL-terminated ASCII */
    V7Run run;
} V7Descriptor;

/* Descriptor storage is constant and remains valid until the library unloads.
   Only trusted, architecture-matching native code may be loaded. */
V7_EXPORT const V7Descriptor *V7_CALL v7_bench_kernel_v1(void);

#ifdef __cplusplus
}
#endif
#endif
