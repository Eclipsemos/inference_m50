#include <atomic>
// Single- or dual-card detector for the SatHex loopback benchmark.
#include <tcim/tcim_runtime.h>
#include <arm_neon.h>
#include <event2/buffer.h>
#include <event2/event.h>
#include <event2/http.h>
#include <jpeglib.h>
#include <arpa/inet.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
using Stamp = Clock::time_point;
constexpr int side = 640, count = 8400;
struct Geometry {
  int w, h, x, y, rw, rh;
  double scale;
};

void check(tcim::Status status) {
  if (status != tcim::OK) throw std::runtime_error("TCIM call failed");
}
void require(bool ok) {
  if (!ok) throw std::runtime_error("Unexpected model or tensor layout");
}

struct JpegError {
  jpeg_error_mgr base;
  std::jmp_buf jump;
};
void fail(j_common_ptr c) { std::longjmp(reinterpret_cast<JpegError*>(c->err)->jump, 1); }

// Keep the libjpeg error handler inside this function, away from C++ locks.
Geometry decode(const Byte* data, size_t n, std::vector<Byte>& ycc) {
  jpeg_decompress_struct c{};
  JpegError error{};
  c.err = jpeg_std_error(&error.base);
  error.base.error_exit = fail;
  if (setjmp(error.jump)) {
    jpeg_destroy_decompress(&c);
    throw std::invalid_argument("Invalid JPEG");
  }
  jpeg_create_decompress(&c);
  jpeg_mem_src(&c, data, n);
  jpeg_read_header(&c, TRUE);
  if (c.image_width > 4096 || c.image_height > 4096 ||
      c.image_width * c.image_height > 4096 * 2048) {
    jpeg_destroy_decompress(&c);
    throw std::invalid_argument("JPEG dimensions out of range");
  }
  bool gray = c.jpeg_color_space == JCS_GRAYSCALE;
  c.out_color_space = gray ? JCS_GRAYSCALE : JCS_YCbCr;
  jpeg_start_decompress(&c);
  int w = c.output_width, h = c.output_height;
  ycc.resize(size_t(w) * h * 3);
  while (c.output_scanline < c.output_height) {
    JSAMPROW row = ycc.data() + w * 3 * c.output_scanline;
    jpeg_read_scanlines(&c, &row, 1);
    if (gray)
      for (int x = w - 1; x >= 0; --x) {
        row[3 * x] = row[x];
        row[3 * x + 1] = row[3 * x + 2] = 128;
      }
  }
  jpeg_finish_decompress(&c);
  jpeg_destroy_decompress(&c);
  double scale = double(side) / std::max(w, h);
  int rw = std::max(1, int(std::nearbyint(w * scale))),
      rh = std::max(1, int(std::nearbyint(h * scale)));
  return {w, h, (side - rw) / 2, (side - rh) / 2, rw, rh, scale};
}

struct Axis {
  int a, b, w;
  Axis(int dest, int in, int out) {
    double s = std::clamp((dest + 0.5) * in / out - 0.5, 0.0, double(in - 1));
    a = int(s);
    b = std::min(a + 1, in - 1);
    w = int(std::nearbyint((s - a) * 2048));
  }
};

void letterbox(const Byte* src, Byte* dst, const Geometry& g) {
  if (g.rw != side || g.rh != side) {
    const uint8x16x3_t gray = {{vdupq_n_u8(114), vdupq_n_u8(128), vdupq_n_u8(128)}};
    for (int i = 0; i < side * side; i += 16) vst3q_u8(dst + 3 * i, gray);
  }
  if (g.w == g.rw && g.h == g.rh) {
    for (int i = 0; i < g.h; ++i)
      std::memcpy(dst + 3 * ((i + g.y) * side + g.x), src + 3 * i * g.w, 3 * g.w);
    return;
  }
  std::vector<Axis> xs;
  xs.reserve(g.rw);
  for (int j = 0; j < g.rw; ++j) xs.emplace_back(j, g.w, g.rw);
  // A pixel crosses at most two rows. Reuse horizontal interpolation.
  alignas(64) uint16_t rows[2][side * 3]{};
  int owner[2] = {-1, -1};
  for (int i = 0; i < g.rh; ++i) {
    Axis y(i, g.h, g.rh);
    for (int k : {y.a, y.b}) {
      if (owner[k & 1] == k) continue;
      owner[k & 1] = k;
      auto* row = rows[k & 1];
      auto* s = src + 3 * g.w * k;
      for (int x = 0; x < g.rw; ++x) {
        auto a = xs[x];
        const Byte *lo = s + 3 * a.a, *hi = s + 3 * a.b;
        for (int c = 0; c < 3; ++c) row[3 * x + c] = (lo[c] * 2048 + (hi[c] - lo[c]) * a.w) >> 4;
      }
    }
    const auto* a = rows[y.a & 1];
    const auto* b = rows[y.b & 1];
    Byte* dst_row = dst + 3 * ((g.y + i) * side + g.x);
    int j = 0;
    for (; j + 8 <= 3 * g.rw; j += 8) {
      const auto top = vld1q_u16(a + j), bot = vld1q_u16(b + j);
      auto mix = [&](uint16x4_t t, uint16x4_t btm) {
        return vadd_u16(vshrn_n_u32(vmull_n_u16(t, 2048 - y.w), 16),
                        vshrn_n_u32(vmull_n_u16(btm, y.w), 16));
      };
      auto val = vcombine_u16(mix(vget_low_u16(top), vget_low_u16(bot)),
                              mix(vget_high_u16(top), vget_high_u16(bot)));
      vst1_u8(dst_row + j, vrshrn_n_u16(val, 2));
    }
    for (; j < 3 * g.rw; ++j)
      dst_row[j] = (((a[j] * (2048 - y.w)) >> 16) + ((b[j] * y.w) >> 16) + 2) >> 2;
  }
}

// Average full-resolution JPEG chroma after letterboxing.
void convert(const Byte* ycc, Byte* nv12) {
  Byte* uv = nv12 + side * side;
  for (int y = 0; y < side; y += 2)
    for (int x = 0; x < side; x += 16) {
      int pos = y * side + x;
      auto a = vld3q_u8(ycc + 3 * pos);
      auto b = vld3q_u8(ycc + 3 * (pos + side));
      vst1q_u8(nv12 + pos, a.val[0]);
      vst1q_u8(nv12 + pos + side, b.val[0]);
      uint8x8x2_t pair;
      for (int j = 0; j < 2; ++j) {
        auto avg = vpadalq_u8(vpaddlq_u8(a.val[j + 1]), b.val[j + 1]);
        pair.val[j] = vrshrn_n_u16(avg, 2);
      }
      vst2_u8(uv, pair);
      uv += 16;
    }
}

struct Box {
  float x, y, r, b, score;
  int cls;
};
bool overlap(const Box& a, const Box& b) {
  if (a.cls != b.cls) return false;
  float w = std::min(a.r, b.r) - std::max(a.x, b.x);
  float h = std::min(a.b, b.b) - std::max(a.y, b.y);
  return w > 0 && h > 0 &&
         w * h > 0.7f * ((a.r - a.x) * (a.b - a.y) + (b.r - b.x) * (b.b - b.y) - w * h);
}

struct Output {
  tcim::Tensor tensor;
  int stride;
  std::vector<uint16_t> buffer;
  void bind(tcim::Module& m, const std::string& name, int channels) {
    auto info = m.GetOutputInfo(name);
    require(info.Shape() == std::vector<int64_t>{1, channels, count} &&
            info.DataType() == tcim::FLOAT16 && info.Stride().at(2) == 2);
    stride = info.Stride().at(1) / 2;
    require(stride >= count && stride <= count + 128);
    tensor = m.GetDevOutput(name);
    buffer.resize(channels * stride);
    require(tensor.Buffer().Size() >= buffer.size() * 2);
  }
  void read() { check(tensor.Buffer().CopyToHost(buffer.data(), buffer.size() * 2)); }
  float at(int c, int i) const {
    __fp16 v;
    std::memcpy(&v, buffer.data() + c * stride + i, 2);
    return float(v);
  }
};

struct Pick {
  tcim::Module model;
  tcim::Tensor values, classes;
  std::array<int32_t, count> ids;
  Pick(const char* path, int id, tcim::Module& detector, const Output& scores)
      : model(tcim::Module::LoadFromFile(path, tcim::Module::Option(id))) {
    require(bool(model) && model.GetInputNum() == 1 && model.GetOutputNum() == 2);
    auto src = detector.GetOutputInfo(detector.GetOutputName(0));
    auto in = model.GetInputInfo("scores");
    require(src.Shape() == in.Shape() && src.DataType() == in.DataType() &&
            src.Stride() == in.Stride());
    check(model.SetDevInput("scores", scores.tensor));
    for (const auto& name : {"best", "labels"}) {
      auto o = model.GetOutputInfo(name);
      bool label = std::string(name) == "labels";
      require(o.Shape() == std::vector<int64_t>{1, 1, count} &&
              o.DataType() == (label ? tcim::INT32 : tcim::FLOAT16) &&
              o.Stride().at(2) == (label ? 4 : 2));
    }
    values = model.GetDevOutput("best");
    classes = model.GetDevOutput("labels");
  }
  void run(uint16_t* best, uint16_t* labels) {
    check(model.Run(true));
    check(values.Buffer().CopyToHost(best, count * 2));
    check(classes.Buffer().CopyToHost(ids.data(), count * 4));
    for (int i = 0; i < count; ++i) {
      require(ids[i] >= 0 && ids[i] < 80);
      labels[i] = ids[i];
    }
  }
};

struct Detector {
  tcim::Module model;
  tcim::Tensor input;
  std::string name;
  Output scores, dist;
  std::vector<Byte> ycc, padded;
  std::vector<Box> boxes, keep;
  alignas(64) std::array<uint16_t, count> best{}, labels{};
  std::unique_ptr<Pick> pick;
  int device;
  explicit Detector(const char* path, int id)
      : model(tcim::Module::LoadFromFile(path, tcim::Module::Option(id))),
        padded(side * side * 3), device(id) {
    require(bool(model) && model.GetInputNum() == 1 && model.GetOutputNum() == 2);
    name = model.GetInputName(0);
    auto in = model.GetInputInfo(name);
    require(in.Format() == tcim::YUV420SP && in.DataType() == tcim::UINT8 &&
            in.Shape() == std::vector<int64_t>{1, 3, side, side});
    input = tcim::Tensor::CreateHostTensor(in.AsContiguous());
    require(input.MemSize() >= side * side * 3 / 2);
    scores.bind(model, model.GetOutputName(0), 80);
    dist.bind(model, model.GetOutputName(1), 4);
    if (auto* path = std::getenv("M50_PICK"))
      pick = std::make_unique<Pick>(path, id, model, scores);
  }
  void reduce() {
    // Positive FP16 sigmoid scores sort in the same order as their unsigned bits.
    best.fill(0);
    labels.fill(0);
    for (int c = 0; c < 80; ++c) {
      const auto* row = scores.buffer.data() + c * scores.stride;
      for (int i = 0; i < count; i += 8) {
        auto a = vld1q_u16(row + i), b = vld1q_u16(best.data() + i);
        auto label = vbslq_u16(vcgtq_u16(a, b), vdupq_n_u16(c), vld1q_u16(labels.data() + i));
        vst1q_u16(labels.data() + i, label);
        vst1q_u16(best.data() + i, vmaxq_u16(a, b));
      }
    }
  }
  void select() {
    if (!pick) reduce();
    boxes.clear();
    keep.clear();
    for (int i = 0; i < count; ++i) {
      if (best[i] < 0x1419) continue;  // First FP16 value above 0.001.
      __fp16 value;
      std::memcpy(&value, &best[i], 2);
      float score = float(value);
      if (!(score > 0.001f && score <= 1)) continue;
      int s = i < 6400 ? 8 : (i < 8000 ? 16 : 32);
      int j = i - (s == 8 ? 0 : (s == 16 ? 6400 : 8000));
      int w = side / s;
      float x = (j % w + 0.5f) * s, y = (j / w + 0.5f) * s;
      boxes.push_back({x - s * dist.at(0, i), y - s * dist.at(1, i), x + s * dist.at(2, i),
                       y + s * dist.at(3, i), score, labels[i]});
    }
    std::stable_sort(boxes.begin(), boxes.end(),
                     [](const Box& a, const Box& b) { return a.score > b.score; });
    for (const auto& box : boxes) {
      if (std::none_of(keep.begin(), keep.end(), [&](const Box& x) { return overlap(x, box); }))
        keep.push_back(box);
      if (keep.size() == 100) break;
    }
  }
  std::array<Stamp, 8> t;
  Geometry geometry{};
  void submit_image(const Byte* data, size_t size, Stamp submit, bool async) {
    t[0] = submit;
    t[1] = Clock::now();
    geometry = decode(data, size, ycc);
    t[2] = Clock::now();
    letterbox(ycc.data(), padded.data(), geometry);
    convert(padded.data(), static_cast<Byte*>(input.Data()));
    t[3] = Clock::now();
    check(model.SetInput(name, input));
    t[4] = Clock::now();
    check(model.Run(!async));
  }
  std::string finish(bool async) {
    if (async) check(model.Sync());
    const auto& g = geometry;
    t[5] = Clock::now();
    if (pick) pick->run(best.data(), labels.data());
    else scores.read();
    dist.read();
    t[6] = Clock::now();
    select();
    std::string out = "{\"items\":[";
    out.reserve(12000);
    char buf[256];
    auto X = [&](float x) { return std::clamp((x - g.x) / g.scale, 0., double(g.w)); };
    auto Y = [&](float y) { return std::clamp((y - g.y) / g.scale, 0., double(g.h)); };
    for (const auto& b : keep) {
      double x = X(b.x), y = Y(b.y);
      std::snprintf(buf, sizeof(buf),
                    "%s{\"cls\":%d,\"score\":%.9g,\"bbox\":[%.10g,%.10g,%.10g,%.10g]}",
                    &b == &keep.front() ? "" : ",", b.cls, b.score, x, y, X(b.r) - x, Y(b.b) - y);
      out += buf;
    }
    t[7] = Clock::now();
    out += "],\"device\":" + std::to_string(device) + ",\"ms\":[";
    for (int i = 1; i < 8; ++i) {
      if (i > 1) out += ",";
      out += std::to_string(std::chrono::duration<double, std::milli>(t[i] - t[i - 1]).count());
    }
    return out + "]}";
  }
};

struct Task {
  evhttp_request* request;
  Stamp submitted;
  std::vector<Byte> jpeg;
  std::string result;
  int code = 200;
};

struct Server {
  std::mutex lock;
  std::condition_variable pending;
  std::atomic<bool> available{false};
  std::chrono::milliseconds spin;
  std::deque<Task> queue, done;
  std::vector<std::unique_ptr<Detector>> detectors;
  std::vector<std::thread> workers, readers;
  // Only the owner may reuse a slot after completion and output readback.
  struct Slot {
    std::mutex lock;
    std::condition_variable changed;
    bool busy = false, stop = false;
    Task task{};
  };
  std::array<Slot, 8> slots;
  bool pipeline = std::getenv("M50_ASYNC") != nullptr;
  int notify = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  bool closing = false;
  explicit Server(const char* model, int n, int ms, const std::string& devices) : spin(ms) {
    if (notify < 0) throw std::runtime_error("eventfd");
    for (int i = 0; i < n; ++i)
      detectors.emplace_back(std::make_unique<Detector>(model, devices[i % devices.size()] - '0'));
    if (pipeline) {
      require(n % (2 * devices.size()) == 0);
      for (int i = 0; i < n; ++i) readers.emplace_back(&Server::collect, this, i);
    }
    for (int i = 0; i < (pipeline ? n / 2 : n); ++i)
      workers.emplace_back(&Server::work, this, i);
  }
  void reply(Task task) {
    {
      std::lock_guard<std::mutex> guard(lock);
      done.push_back(std::move(task));
    }
    eventfd_write(notify, 1);
  }
  void collect(int index) {
    auto& slot = slots[index];
    std::unique_lock<std::mutex> guard(slot.lock);
    for (;;) {
      slot.changed.wait(guard, [&] { return slot.stop || slot.busy; });
      if (!slot.busy) return;
      auto task = std::move(slot.task);
      guard.unlock();
      try {
        task.result = detectors[index]->finish(true);
      } catch (const std::exception& e) {
        task.code = 500;
        std::cerr << e.what() << std::endl;
      }
      reply(std::move(task));
      guard.lock();
      slot.busy = false;
      slot.changed.notify_all();
    }
  }
  void work(int first) {
    int index = first;
    auto deadline = Clock::now();
    for (;;) {
      auto& slot = slots[index];
      if (pipeline) {
        std::unique_lock<std::mutex> hold(slot.lock);
        slot.changed.wait(hold, [&] { return !slot.busy; });
      }
      std::unique_lock<std::mutex> guard(lock);
      if (!closing && queue.empty() && Clock::now() < deadline) {
        available.store(false, std::memory_order_release);
        guard.unlock();
        while (!available.load(std::memory_order_acquire) && Clock::now() < deadline) {
          for (int i = 0; i < 64; ++i) asm volatile("yield");
        }
        guard.lock();
      }
      pending.wait(guard, [this] { return closing || !queue.empty(); });
      if (queue.empty()) return;
      Task task = std::move(queue.front());
      queue.pop_front();
      guard.unlock();
      try {
        auto& detector = detectors[index];
        detector->submit_image(task.jpeg.data(), task.jpeg.size(), task.submitted, pipeline);
        if (pipeline) {
          std::lock_guard<std::mutex> hold(slot.lock);
          slot.task = std::move(task);
          slot.busy = true;
          slot.changed.notify_one();
          index = index == first ? first + detectors.size() / 2 : first;
          deadline = Clock::now() + spin;
          continue;
        }
        task.result = detector->finish(false);
      } catch (const std::invalid_argument&) {
        task.code = 400;
      } catch (const std::exception& e) {
        task.code = 500;
        std::cerr << e.what() << std::endl;
      }
      reply(std::move(task));
      deadline = Clock::now() + spin;
    }
  }
  static void receive(evhttp_request* req, void* ctx) {
    auto& s = *static_cast<Server*>(ctx);
    auto* input = evhttp_request_get_input_buffer(req);
    size_t n = evbuffer_get_length(input);
    if (evhttp_request_get_command(req) != EVHTTP_REQ_POST || !n || n > 10000000) {
      evhttp_send_error(req, 400, nullptr);
      return;
    }
    Task task{req, Clock::now(), std::vector<Byte>(n), {}};
    if (evbuffer_remove(input, task.jpeg.data(), n) != int(n)) {
      evhttp_send_error(req, 400, nullptr);
      return;
    }
    std::unique_lock<std::mutex> guard(s.lock);
    if (s.queue.size() >= 32) {
      guard.unlock();
      evhttp_send_error(req, 503, nullptr);
      return;
    }
    evhttp_request_own(req);
    s.queue.push_back(std::move(task));
    guard.unlock();
    s.available.store(true, std::memory_order_release);
    s.pending.notify_one();
  }
  static void send_ready(evutil_socket_t fd, short, void* ctx) {
    auto& s = *static_cast<Server*>(ctx);
    eventfd_t val;
    eventfd_read(fd, &val);
    std::deque<Task> replies;
    {
      std::lock_guard<std::mutex> guard(s.lock);
      replies.swap(s.done);
    }
    for (auto& t : replies) {
      if (!evhttp_request_get_connection(t.request)) {
        evhttp_request_free(t.request);
        continue;
      }
      if (t.code != 200) {
        evhttp_send_error(t.request, t.code, nullptr);
        continue;
      }
      evhttp_add_header(evhttp_request_get_output_headers(t.request), "Content-Type",
                        "application/json");
      auto* b = evhttp_request_get_output_buffer(t.request);
      evbuffer_add(b, t.result.data(), t.result.size());
      evhttp_send_reply(t.request, 200, "OK", b);
    }
  }
  ~Server() {
    {
      std::lock_guard<std::mutex> guard(lock);
      closing = true;
    }
    available.store(true, std::memory_order_release);
    pending.notify_all();
    for (auto& w : workers) w.join();
    for (auto& slot : slots) {
      std::lock_guard<std::mutex> guard(slot.lock);
      slot.stop = true;
      slot.changed.notify_all();
    }
    for (auto& w : readers) w.join();
    send_ready(notify, 0, this);
    close(notify);
  }
};
[[maybe_unused]] void quit(evutil_socket_t, short, void* base) {
  event_base_loopbreak(static_cast<event_base*>(base));
}
}  // namespace

#ifndef M50_INPUT_BENCH
int main(int argc, char** argv) try {
  if (argc != 4 && argc != 5)
    throw std::invalid_argument("Usage: detector MODEL.hmm WORKERS SPIN_MS [0|1|01]");
  std::string devices = argc == 5 ? argv[4] : "0";
  if (devices != "0" && devices != "1" && devices != "01")
    throw std::invalid_argument("Invalid device selection");
  int n = std::stoi(argv[2]);
  if (n < int(devices.size()) || n > 8) throw std::invalid_argument("Use 1 to 8 workers, at least one per device");
  std::signal(SIGPIPE, SIG_IGN);
  auto* base = event_base_new();
  auto* http = evhttp_new(base);
  evhttp_set_max_body_size(http, 10000000);
  evhttp_set_timeout(http, 3);
  auto* socket = evhttp_bind_socket_with_handle(http, "127.0.0.1", 0);
  if (!socket) throw std::runtime_error("Cannot bind loopback port");
  sockaddr_in addr{};
  socklen_t len = sizeof(addr);
  if (getsockname(evhttp_bound_socket_get_fd(socket), reinterpret_cast<sockaddr*>(&addr), &len))
    throw std::runtime_error("Cannot query port");
  {
    int ms = std::stoi(argv[3]);
    if (ms < 0 || ms > 250) throw std::invalid_argument("Spin duration must be 0..250 ms");
    Server server(argv[1], n, ms, devices);
    evhttp_set_cb(http, "/detect", Server::receive, &server);
    auto* done = event_new(base, server.notify, EV_READ | EV_PERSIST, Server::send_ready, &server);
    auto* stop = evsignal_new(base, SIGTERM, quit, base);
    event_add(done, nullptr);
    event_add(stop, nullptr);
    std::cout << "PORT " << ntohs(addr.sin_port) << std::endl;
    event_base_dispatch(base);
    event_free(done);
    event_free(stop);
  }
  evhttp_free(http);
  event_base_free(base);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
#endif
