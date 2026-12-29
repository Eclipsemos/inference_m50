// Synchronous RGA letterbox into preallocated NV12. Caller owns both arrays.
#include <cstdio>
#include <cstring>
#include <im2d.h>

extern "C" unsigned acquire(void* data, int bytes) {
  return importbuffer_virtualaddr(data, bytes);
}

extern "C" void drop(unsigned handle) { releasebuffer_handle(handle); }

extern "C" int scale_nv12(void* src, void* dst, int w, int h, int rh,
                          unsigned source, unsigned target) {
  if (w <= 0 || h <= 0 || w % 16 || h % 2 || rh <= 0 || rh > 640 || rh % 4)
    return -1;
  auto in = source ? wrapbuffer_handle(source, w, h, RK_FORMAT_YCbCr_420_SP)
                   : wrapbuffer_virtualaddr(src, w, h, RK_FORMAT_YCbCr_420_SP);
  auto out = target ? wrapbuffer_handle(target, 640, 640, RK_FORMAT_YCbCr_420_SP)
                    : wrapbuffer_virtualaddr(dst, 640, 640, RK_FORMAT_YCbCr_420_SP);
  im_rect from{0, 0, w, h}, to{0, (640 - rh) / 2, 640, rh};
  auto status = improcess(in, out, {}, from, to, {}, IM_SYNC);
  if (status != IM_STATUS_SUCCESS) {
    std::fprintf(stderr, "RGA: %s\n", imStrError(status));
    return -1;
  }
  return 0;
}
