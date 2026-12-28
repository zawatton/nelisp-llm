// Small synthetic-logit oracle against the pinned llama.cpp b13726 library.
#include "llama.h"
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const std::string mode(argv[1]);
    std::vector<llama_token_data> data;
    std::stringstream input(argv[2]);
    std::string field;
    while (std::getline(input, field, ',')) {
        data.push_back({(llama_token) data.size(), std::stof(field), 0.0f});
    }
    if (data.empty()) return 2;
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (mode == "greedy") {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode.rfind("top-k:", 0) == 0) {
        const int k = std::stoi(mode.substr(6));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(k));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_free(chain);
        return 2;
    }
    llama_token_data_array candidates{data.data(), data.size(), -1, false};
    llama_sampler_apply(chain, &candidates);
    if (candidates.selected < 0 || (size_t) candidates.selected >= candidates.size) {
        llama_sampler_free(chain);
        return 3;
    }
    std::cout << candidates.data[candidates.selected].id << '\n';
    llama_sampler_free(chain);
}
