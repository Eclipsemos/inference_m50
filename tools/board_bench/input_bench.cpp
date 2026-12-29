// In-memory controls. Predecoded images never cross an HTTP socket.
#define M50_INPUT_BENCH
#include "detector.cpp"
#include <filesystem>
#include <fstream>
#include <numeric>

struct Frame {
  Geometry geo;
  std::vector<Byte> jpeg, ycc, nv12;
  std::string reference;
};

int main(int argc, char** argv) try {
  if (argc != 3) return 1;
  std::vector<std::filesystem::path> paths;
  for (auto& file : std::filesystem::directory_iterator(argv[2]))
    if (file.path().extension() == ".jpg") paths.push_back(file.path());
  std::sort(paths.begin(), paths.end());
  require(paths.size() >= 512);
  std::vector<Frame> frames(512);
  std::vector<Byte> scratch(side * side * 3);
  for (size_t i = 0; i < frames.size(); ++i) {
    Frame& f = frames[i];
    std::ifstream stream(paths[i], std::ios::binary);
    f.jpeg.assign(std::istreambuf_iterator<char>(stream), {});
    f.geo = decode(f.jpeg.data(), f.jpeg.size(), f.ycc);
    f.nv12.resize(side * side * 3 / 2);
    letterbox(f.ycc.data(), scratch.data(), f.geo);
    convert(scratch.data(), f.nv12.data());
  }
  Detector d(argv[1], 0);
  for (int warm = 0; warm < 8; ++warm) {
    auto& f = frames[warm];
    d.submit_image(f.jpeg.data(), f.jpeg.size(), Clock::now(), false);
    d.finish(false);
  }
  const char* names[] = {"jpeg", "ycc", "nv12"};
  for (int round = 0; round < 3; ++round) {
    std::array<std::vector<double>, 3> ms;
    for (size_t i = 0; i < frames.size(); ++i) {
      auto& f = frames[i];
      for (int j = 0; j < 3; ++j) {
        int k = (round + i + j) % 3;
        auto begin = Clock::now();
        if (!k) {
          d.submit_image(f.jpeg.data(), f.jpeg.size(), begin, false);
        } else {
          d.t.fill(begin);
          d.geometry = f.geo;
          auto* dst = static_cast<Byte*>(d.input.Data());
          if (k == 1) {
            letterbox(f.ycc.data(), d.padded.data(), f.geo);
            convert(d.padded.data(), dst);
          } else {
            std::memcpy(dst, f.nv12.data(), f.nv12.size());
          }
          d.t[3] = Clock::now();
          check(d.model.SetInput(d.name, d.input));
          d.t[4] = Clock::now();
          check(d.model.Run(true));
        }
        auto result = d.finish(false);
        ms[k].push_back(std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
        result.resize(result.find(",\"device\":"));
        if (f.reference.empty()) f.reference = result;
        require(f.reference == result);
      }
    }
    for (int i = 0; i < 3; ++i) {
      auto& samples = ms[i];
      std::sort(samples.begin(), samples.end());
      std::cout << "{\"mode\":\"" << names[i] << "\",\"round\":" << round
                << ",\"count\":" << samples.size() << ",\"mean_ms\":"
                << std::accumulate(samples.begin(), samples.end(), 0.) / samples.size()
                << ",\"p50_ms\":" << samples[255] << ",\"p99_ms\":" << samples[506] << "}" << std::endl;
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
