// Self-contained GPT-2 text completion. No network, model downloads or telemetry.
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#endif
#include "runtime.hpp"
#include <sstream>
#include <chrono>
#include <iomanip>
#include <filesystem>
using namespace precision;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
static fs::path base_folder(const char *exe) {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    auto n = GetModuleFileNameW(nullptr, &buf[0], DWORD(buf.size()));
    if (n > 0 && n < buf.size()) {
        buf.resize(n);
        return fs::path(buf).parent_path();
    }
#else
    std::error_code ec;
    auto self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec)
        return self.parent_path();
#endif
    return fs::absolute(exe).parent_path();
}
static std::vector<std::string> arguments(int argc, char **argv) {
#ifdef _WIN32
    int n = 0;
    auto wide = CommandLineToArgvW(GetCommandLineW(), &n);
    if (wide && n == argc) {
        std::vector<std::string> args;
        for (int i = 0; i < n; ++i) {
            int len = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
            need(len > 0, "Could not read program arguments");
            std::string s(len, '\0');
            WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, &s[0], len, nullptr, nullptr);
            s.resize(len - 1);
            args.push_back(s);
        }
        LocalFree(wide);
        return args;
    }
    if (wide)
        LocalFree(wide);
#endif
    return {argv, argv + argc};
}
static int integer(const std::string &s, int limit) {
    std::size_t used = 0;
    int n = std::stoi(s, &used);
    need(used == s.size() && n > 0 && n <= limit, "Argument out of range");
    return n;
}
static int best(const Vec &z) { return int(std::max_element(z.begin(), z.end()) - z.begin()); }
static void show(std::string s) {
    for (char &c : s)
        if (((unsigned char)c < 32 && c != '\t' && c != '\n') || c == 127)
            c = ' ';
    std::cout << s << std::flush;
}
static void print_ids(const std::vector<int> &v) {
    for (size_t i = 0; i < v.size(); i++)
        std::cout << (i ? " " : "") << v[i];
    std::cout << "\n";
}
static void verify(Model &net, const fs::path &source, const fs::path &dest) {
    std::ifstream f(source);
    need(bool(f), "Could not open audit prompts");
    need(!fs::exists(dest), "Audit output already exists");
    std::ofstream of(dest, std::ios::binary);
    need(bool(of), "Could not create audit output");
    std::string line;
    int n = 0;
    while (std::getline(f, line)) {
        need(line.size() < 32768, "Audit line too long");
        std::istringstream ss(line);
        std::vector<int> v;
        int i;
        while (ss >> i) {
            need(i >= 0 && i < vocab, "Bad token ID");
            v.push_back(i);
        }
        need(ss.eof() && !v.empty() && v.size() <= ctx && ++n <= 10000, "Bad audit input");
        net.reset();
        bool cached = v.size() > 1;
        int last = v.back();
        if (cached)
            v.pop_back();
        Vec logits = net.forward(v);
        if (cached)
            logits = net.forward({last});
        of.write(reinterpret_cast<const char *>(logits.data()), vocab * sizeof(float));
        need(bool(of), "Audit output failed");
        std::cout << best(logits) << "\n";
    }
    need(n > 0, "No audit rows");
    of.close();
    need(bool(of), "Audit output could not be flushed");
}
static void complete(Model &net, const BPE &tok, const std::string &prompt, int count, bool no_stop,
                     bool quiet) {
    const auto ids = tok.encode(prompt);
    need(!ids.empty() && ids.size() <= ctx, "Use a nonempty prompt of at most 1024 tokens");
    const int wanted = std::min(count, ctx + 1 - int(ids.size()));
    std::vector<int> generated;
    generated.reserve(wanted);
    net.reset();
    auto start = Clock::now();
    auto first = best(net.forward(ids));
    generated.push_back(first);
    auto mid = Clock::now();
    for (int j = 1; j < wanted && (no_stop || generated.back() != 50256); j++) {
        generated.push_back(best(net.forward({generated.back()})));
    }
    auto end = Clock::now();
    if (quiet)
        print_ids(generated);
    else {
        std::string more;
        for (int t : generated)
            if (t != 50256)
                more += tok.decode(t);
        std::cout << "\n";
        show(prompt + more);
        std::cout << "\n\n";
    }
    const double pre = std::chrono::duration<double>(mid - start).count();
    const double dec = std::chrono::duration<double>(end - mid).count();
    std::cerr << std::fixed << std::setprecision(3) << ids.size() << " input tokens | "
              << generated.size() << " generated | first token " << pre * 1e3 << " ms";
    if (generated.size() > 1 && dec > 0)
        std::cerr << " | cached " << (generated.size() - 1) / dec << " tokens/s";
    if (pre + dec > 0)
        std::cerr << " | total " << generated.size() / (pre + dec) << " tokens/s";
    std::cerr << "\n";
}
static int program(int argc, char **argv) {
    auto args = arguments(argc, argv);
    auto dir = base_folder(argv[0]);
    fs::path model = dir / "model.bin", tokens = dir / "tokens.bin", audit, out;
    int threads = 4, count = 32;
    bool batch = false, ids = false, fixed = false;
    std::string prompt;
    for (int i = 1; i < argc; i++) {
        auto a = args.at(i);
        auto next = [&]() {
            need(i + 1 < argc, "Missing argument for " + a);
            return args.at(++i);
        };
        if (a == "--help" || a == "-h") {
            std::cout << "PrecisionGPT | GPT-2 small, CPU only, greedy text continuation\n"
                      << "  --prompt \"Once upon a time\"    one prompt, otherwise interactive\n"
                      << "  --count N   request 1..1024 tokens (default 32, context 1024)\n"
                      << "  --threads N  1..64 workers (default 4)\n"
                      << "  --model FILE  --tokens FILE   default next to this executable\n"
                      << "  --ids   print generated token IDs     --fixed   ignore end token\n"
                      << "  --encode   encode each stdin line into space-separated token IDs\n"
                      << "  --verify INPUT --logits OUTPUT   cached final logits for ID rows\n";
            return 0;
        } else if (a == "--prompt")
            prompt = next();
        else if (a == "--count")
            count = integer(next(), ctx);
        else if (a == "--threads")
            threads = integer(next(), 64);
        else if (a == "--model")
            model = fs::u8path(next());
        else if (a == "--tokens")
            tokens = fs::u8path(next());
        else if (a == "--verify")
            audit = fs::u8path(next());
        else if (a == "--logits")
            out = fs::u8path(next());
        else if (a == "--encode")
            batch = true;
        else if (a == "--ids")
            ids = true;
        else if (a == "--fixed")
            fixed = true;
        else
            throw std::runtime_error("Unknown option " + a);
    }
    need(audit.empty() == out.empty(), "Use both --verify and --logits");
    BPE tok(tokens);
    if (batch) {
        std::string s;
        while (std::getline(std::cin, s))
            print_ids(tok.encode(s));
        return 0;
    }
    Model net(model, threads);
    if (!audit.empty()) {
        verify(net, audit, out);
        return 0;
    }
    if (!prompt.empty()) {
        complete(net, tok, prompt, count, fixed, ids);
        return 0;
    }
    std::cerr << "PrecisionGPT   /   GPT-2 small   /   CPU x64   /   " << threads << " threads\n"
              << "Offline text completion. A small 2019 model can be wrong or offensive.\n"
              << "Write the beginning of a sentence. Enter a blank line to quit.\n"
              << "Try   The first time I saw the ocean\n";
    for (;;) {
        std::cerr << "\nPrompt > ";
        if (!std::getline(std::cin, prompt) || prompt.empty())
            break;
        try {
            complete(net, tok, prompt, count, fixed, ids);
        } catch (const std::exception &e) {
            std::cerr << "Input error. " << e.what() << "\n";
            net.reset();
        }
    }
    return 0;
}
int precision_main(int argc, char **argv) {
#ifdef _WIN32
    auto old_out = GetConsoleOutputCP(), old_in = GetConsoleCP();
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    int result = 0;
    try {
        result = program(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "Unable to continue. " << e.what() << "\n";
        if (argc == 1) {
            std::cerr << "Press Enter to close.\n";
            std::cin.get();
        }
        result = 1;
    }
#ifdef _WIN32
    if (old_out)
        SetConsoleOutputCP(old_out);
    if (old_in)
        SetConsoleCP(old_in);
#endif
    return result;
}
