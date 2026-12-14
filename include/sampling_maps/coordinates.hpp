#pragma once
// Shared by the native index and the freestanding WebAssembly reader.
namespace lsm {
constexpr bool contains_axis(unsigned lo,unsigned hi,unsigned x){return lo<=x&&x<hi;}
constexpr bool intersects_axis(unsigned a,unsigned b,unsigned c,unsigned d){return a<d&&c<b;}
}
