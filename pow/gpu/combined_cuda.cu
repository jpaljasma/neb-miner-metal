// The ticket that covers every model slot on CUDA. The contract is in combined_cuda.h.
//
// One thread evaluates one nonce: it derives the key from the header, reads the 8 digest words of each slot and
// hashes digest_0 || ... || digest_(k-1) || key with BLAKE3. The input is 32 k + 32 bytes, at most 544, so it is one
// chunk of 64-byte blocks.
#include "combined_cuda.h"
#include <cuda_runtime.h>
#include <stdlib.h>
#include "shares.h"

#define THREADS 256

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static __device__ __constant__ uint32_t kIV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                                  0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

static __device__ __forceinline__ void g3(uint32_t *v, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  v[a] = v[a] + v[b] + mx; v[d] = rotr32(v[d] ^ v[a], 16);
  v[c] = v[c] + v[d];      v[b] = rotr32(v[b] ^ v[c], 12);
  v[a] = v[a] + v[b] + my; v[d] = rotr32(v[d] ^ v[a], 8);
  v[c] = v[c] + v[d];      v[b] = rotr32(v[b] ^ v[c], 7);
}

// out may be cv: cv is read before out is written.
static __device__ void b3_compress(const uint32_t cv[8], const uint32_t blk[16], uint32_t blen, uint32_t flags, uint32_t out[8]) {
  const uint8_t perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t m[16], v[16];
  for (int i = 0; i < 16; i++) m[i] = blk[i];
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  v[8] = kIV[0]; v[9] = kIV[1]; v[10] = kIV[2]; v[11] = kIV[3];
  v[12] = 0; v[13] = 0; v[14] = blen; v[15] = flags;
  for (int r = 0; r < 7; r++) {
    g3(v, 0, 4, 8, 12, m[0], m[1]);   g3(v, 1, 5, 9, 13, m[2], m[3]);
    g3(v, 2, 6, 10, 14, m[4], m[5]);  g3(v, 3, 7, 11, 15, m[6], m[7]);
    g3(v, 0, 5, 10, 15, m[8], m[9]);  g3(v, 1, 6, 11, 12, m[10], m[11]);
    g3(v, 2, 7, 8, 13, m[12], m[13]); g3(v, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t t[16];
      for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

// digests: slot s at word s * stride, 8 words per nonce.
__global__ void combine_kernel(const uint32_t *__restrict__ digests, size_t stride, uint32_t k,
                               const uint32_t *__restrict__ h0, uint32_t start, uint32_t count,
                               const uint32_t *__restrict__ bound, uint32_t *hits, uint32_t max_hits) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint32_t nonce = start + i;
  uint32_t b0[16], b1[16], cv[8], key[8], blk[16];
  for (int j = 0; j < 16; j++) { b0[j] = h0[j]; b1[j] = j < 4 ? h0[16 + j] : 0u; }
  b1[3] = nonce;  // header word 19: the nonce
  for (int j = 0; j < 8; j++) cv[j] = kIV[j];
  b3_compress(cv, b0, 64, 1u, cv);
  b3_compress(cv, b1, 16, 2u | 8u, key);
  // the words of digest_0 || ... || digest_(k-1) || key, 16 per block; the last block ends the chunk and is the root
  const uint32_t words = 8u * k + 8u, blocks = (words + 15u) / 16u;
  for (int j = 0; j < 8; j++) cv[j] = kIV[j];
  for (uint32_t b = 0; b < blocks; b++) {
    for (uint32_t j = 0; j < 16; j++) {
      const uint32_t w = 16u * b + j;
      if (w < 8u * k) blk[j] = digests[(size_t)(w / 8u) * stride + 8u * (size_t)i + (w & 7u)];
      else blk[j] = w < words ? key[w - 8u * k] : 0u;
    }
    const uint32_t left = words - 16u * b;
    b3_compress(cv, blk, 4u * (left < 16u ? left : 16u), (b == 0 ? 1u : 0u) | (b + 1 == blocks ? 2u | 8u : 0u), cv);
  }
  bool ok = true;
  for (int j = 7; j >= 0; j--) {
    if (cv[j] != bound[j]) { ok = cv[j] < bound[j]; break; }
  }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

struct neb_combined {
  int device;
  uint32_t slots, capacity, max_hits;
  uint32_t *d_digests, *d_header, *d_bound, *d_hits;
};

#define TRY(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return (int)e_; } while (0)

extern "C" {

int neb_combined_open(int device, uint32_t slots, uint32_t capacity, uint32_t max_hits, neb_combined **out) {
  if (slots == 0 || slots > NEB_MAX_SLOTS || capacity == 0 || max_hits == 0) return (int)cudaErrorInvalidValue;
  neb_combined *c = (neb_combined *)calloc(1, sizeof *c);
  if (!c) return (int)cudaErrorMemoryAllocation;
  c->device = device;
  c->slots = slots;
  c->capacity = capacity;
  c->max_hits = max_hits;
  cudaError_t e = cudaSetDevice(device);
  if (e == cudaSuccess) e = cudaMalloc(&c->d_digests, (size_t)slots * capacity * 32);
  if (e == cudaSuccess) e = cudaMalloc(&c->d_header, 80);
  if (e == cudaSuccess) e = cudaMalloc(&c->d_bound, 32);
  if (e == cudaSuccess) e = cudaMalloc(&c->d_hits, ((size_t)max_hits + 1) * 4);
  if (e != cudaSuccess) {
    neb_combined_close(c);
    return (int)e;
  }
  *out = c;
  return 0;
}

uint32_t *neb_combined_digests(neb_combined *c, uint32_t slot) {
  return slot < c->slots ? c->d_digests + (size_t)slot * c->capacity * 8 : NULL;
}

int neb_combined_run(neb_combined *c, const uint8_t *header, uint32_t start, uint32_t count, uint32_t k,
                     const uint8_t *bound, uint32_t *hits, uint32_t *nhits) {
  if (count == 0 || count > c->capacity || k == 0 || k > c->slots) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(c->device));
  TRY(cudaMemcpy(c->d_header, header, 80, cudaMemcpyHostToDevice));
  TRY(cudaMemcpy(c->d_bound, bound, 32, cudaMemcpyHostToDevice));
  TRY(cudaMemset(c->d_hits, 0, 4));
  combine_kernel<<<(count + THREADS - 1) / THREADS, THREADS>>>(c->d_digests, (size_t)c->capacity * 8, k, c->d_header,
                                                               start, count, c->d_bound, c->d_hits, c->max_hits);
  TRY(cudaGetLastError());
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, c->d_hits, 4, cudaMemcpyDeviceToHost));
  *nhits = found;
  if (found > 0)
    TRY(cudaMemcpy(hits, c->d_hits + 1, (size_t)(found < c->max_hits ? found : c->max_hits) * 4, cudaMemcpyDeviceToHost));
  return 0;
}

void neb_combined_close(neb_combined *c) {
  if (!c) return;
  cudaSetDevice(c->device);
  cudaFree(c->d_digests);
  cudaFree(c->d_header);
  cudaFree(c->d_bound);
  cudaFree(c->d_hits);
  free(c);
}

}  // extern "C"
