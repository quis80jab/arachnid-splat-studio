// CPU-only libc++ serialization proof. No training/runtime/GPU includes.
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _LIBCPP_VERSION
#error This probe establishes libc++ serialization only.
#endif

static std::string serialize(const std::mt19937_64& engine) {
    std::ostringstream out;
    out << engine;
    return out.str();
}

static bool native_roundtrip(const std::string& text) {
    std::mt19937_64 engine;
    std::istringstream input(text);
    if (!(input >> engine)) return false;
    input >> std::ws;
    return input.eof() && serialize(engine) == text;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("one bounded RNG text file required");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file) throw std::runtime_error("cannot read RNG input");
        std::string text;
        char ch = 0;
        while (file.get(ch)) {
            if (text.size() >= 65536) throw std::runtime_error("RNG byte bound");
            text.push_back(ch);
        }
        std::mt19937_64 expected(1);
        for (int i = 0; i < 2; ++i) (void)expected();
        if (serialize(expected) != text) throw std::runtime_error("seed1 plus two draws differs from actual checkpoint");
        if (!native_roundtrip(text)) throw std::runtime_error("actual checkpoint does not roundtrip");
        std::istringstream input(text);
        std::mt19937_64 restored;
        input >> restored;
        std::ostringstream future;
        for (int i = 0; i < 16; ++i) {
            const auto a = expected(), b = restored();
            if (a != b) throw std::runtime_error("future draw mismatch");
            if (i) future << ' ';
            future << a;
        }
        const auto first_space = text.find(' '), last_space = text.rfind(' ');
        const std::vector<std::string> corruptions{
            text + " 2", text.substr(0, last_space), "0" + text,
            "18446744073709551616" + text.substr(first_space),
            "-1" + text.substr(first_space), text + " garbage",
            text.substr(0, first_space) + "  " + text.substr(first_space + 1)};
        for (const auto& value : corruptions)
            if (native_roundtrip(value)) throw std::runtime_error("noncanonical/corrupt state accepted");
        std::istringstream words(text);
        std::string word;
        unsigned count = 0;
        while (words >> word) ++count;
        if (count != 312) throw std::runtime_error("unverified libc++ profile");
        std::cout << "{\"libcppVersion\":" << _LIBCPP_VERSION
                  << ",\"stateWords\":" << count
                  << ",\"seed\":1,\"draws\":2,\"exactSeedState\":true,\"canonicalRoundtrip\":true"
                  << ",\"futureDrawsMatched\":16,\"corruptionRefusals\":" << corruptions.size()
                  << ",\"nextDraws\":\"" << future.str() << "\",\"gpuExecuted\":false}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
