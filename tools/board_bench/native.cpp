// TCIM Lite C++ control for Python's synchronous native throughput benchmark.
#include <tcim/tcim_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double now() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
static void check(tcim::Status status) {
    if (status != tcim::OK) {
        std::cerr << "TCIM error " << status << std::endl;
        std::exit(1);
    }
}

static void run(const char* path, int round, int threads, int seconds, const std::string& devices) {
    std::atomic<int> ready{0}, done{0};
    std::vector<std::thread> pool;
    std::vector<double> starts(threads), ends(threads);
    std::vector<int> counts(threads);
    std::vector<uint64_t> checks(threads);
    for (int i = 0; i < threads; ++i) {
        pool.emplace_back([&, i]() {
            auto m = tcim::Module::LoadFromFile(path, tcim::Module::Option(devices[i % devices.size()] - '0'));
            if (!m) std::exit(2);
            auto name = m.GetInputName(0);
            auto input = tcim::Tensor::CreateHostTensor(m.GetInputInfo(name).AsContiguous());
            auto p = static_cast<unsigned char*>(input.Data());
            std::mt19937 random(20261225 + i);
            for (size_t j = 0; j < input.MemSize(); ++j) p[j] = random() & 255;
            check(m.SetInput(name, input));
            for (int n = 0; n < 10; ++n) check(m.Run(true));
            ++ready;
            while (ready < threads) std::this_thread::yield();
            const double start = now();
            double t = start;
            int count = 0;
            while (t - start < seconds) {
                check(m.Run(true));
                ++count;
                t = now();
            }
            starts[i] = start;
            ends[i] = t;
            counts[i] = count;
            ++done;
            while (done < threads) std::this_thread::yield();
            auto output = m.GetOutput(m.GetOutputName(0));
            auto data = static_cast<unsigned char*>(output.Data());
            if (!data || !output.MemSize()) std::exit(3);
            for (size_t j = 0; j < output.MemSize(); ++j)
                checks[i] = checks[i] * 131 + data[j];
        });
    }
    for (auto& worker : pool) worker.join();
    double wall = *std::max_element(ends.begin(),ends.end()) - *std::min_element(starts.begin(),starts.end());
    int total = 0;
    std::cout << "{\"round\":" << round << ",\"threads\":" << threads
              << ",\"seconds\":" << wall << ",\"counts\":[";
    for (int i = 0; i < threads; ++i) {
        total += counts[i];
        std::cout << (i ? "," : "") << counts[i];
    }
    std::cout << "],\"checks\":[";
    for (int i = 0; i < threads; ++i) std::cout << (i ? "," : "") << checks[i];
    std::string model(path);
    std::cout << "],\"devices\":\"" << devices << "\",\"ips\":" << total / wall << ",\"model\":\""
              << model.substr(model.find_last_of('/') + 1) << "\"}" << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    if (argc == 3 && std::string(argv[1]) == "--dual") {
        const std::string cards[] = {"0", "1", "01", "01"};
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 4; ++k) {
                int i = (k + r) % 4;
                run(argv[2], r, i == 3 ? 8 : 4, 4, cards[i]);
            }
        }
        return 0;
    }
    for (int i = 1; i < argc; ++i)
        for (int r = 0; r < 3; ++r) {
            run(argv[i], r, r % 2 ? 4 : 1, 10, "0");
            run(argv[i], r, r % 2 ? 1 : 4, 10, "0");
        }
}
