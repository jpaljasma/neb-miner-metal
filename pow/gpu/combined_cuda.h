#ifndef NEB_COMBINED_CUDA_H
#define NEB_COMBINED_CUDA_H
// The ticket that covers every model slot (neb_combined_ticket of pow/ref/shares.h) on a CUDA device. A kernel of
// nebhash2_cuda.h or nebhash2_table_cuda.h writes the gradient digests of one slot for a range of nonces into the
// memory of this handle; neb_combined_run then hashes, for each nonce, the digests of the slots and the key, and
// reports the nonces whose ticket is not above the bound. The status values are cudaError_t codes; 0 is success. A
// handle belongs to one device and must be used from one thread at a time.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct neb_combined neb_combined;

// Room for the digests of `slots` slots (1 to NEB_MAX_SLOTS) over `capacity` nonces, and for max_hits hits.
int neb_combined_open(int device, uint32_t slots, uint32_t capacity, uint32_t max_hits, neb_combined **out);
// The device memory for the digests of `slot`: 8 words per nonce, capacity nonces. NULL when slot is out of range.
uint32_t *neb_combined_digests(neb_combined *c, uint32_t slot);
// The nonces start .. start + count - 1 of the header whose ticket over the digests of the slots 0 .. k - 1 is not
// above bound. The digests of every slot must have been written for the same header, start and count. As
// neb_scan_run of scan_cuda.h for hits and nhits.
int neb_combined_run(neb_combined *c, const uint8_t *header, uint32_t start, uint32_t count, uint32_t k,
                     const uint8_t *bound, uint32_t *hits, uint32_t *nhits);
void neb_combined_close(neb_combined *c);

#ifdef __cplusplus
}
#endif
#endif
