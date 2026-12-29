// Small synthetic-logit oracle against the pinned llama.cpp b13726 library.
#include "llama.h"
#include "reasoning-budget.h"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

extern llama_sampler * llama_sampler_init_dry_testing(
    float, float, int32_t, int32_t,
    const std::vector<std::vector<llama_token>> &);

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const std::string mode(argv[1]);
    std::vector<llama_token_data> data;
    if (mode == "infill-eog" || mode == "infill-prefix") {
        std::stringstream spec(argv[2]);
        std::string eog_s, text_s;
        if (!std::getline(spec, eog_s, ':') || !std::getline(spec, text_s, ':')) return 2;
        const int first = std::stoi(eog_s);
        const int second = std::stoi(text_s);
        data.resize(std::max(first, second) + 1);
        for (size_t i = 0; i < data.size(); ++i) data[i] = {(llama_token) i, -1000.0f, 0.0f};
        if (mode == "infill-eog") {
            data[first].logit = 0.0f;
            data[second].logit = -0.5f;
        } else {
            data[first].logit = -0.1f;
            data[second].logit = 0.0f;
        }
    } else {
        std::stringstream input(argv[2]);
        std::string field;
        while (std::getline(input, field, ',')) {
            data.push_back({(llama_token) data.size(), std::stof(field), 0.0f});
        }
    }
    if (data.empty()) return 2;
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_model * model = nullptr;
    bool support = false;
    if (mode == "greedy") {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode == "logit-bias") {
        const llama_logit_bias bias[] = {{0, -2.0f}};
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(
            (int32_t) data.size(), 1, bias));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode == "logit-bias-duplicates") {
        const llama_logit_bias bias[] = {{0, -6.0f}, {0, -6.0f}};
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(
            (int32_t) data.size(), 2, bias));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode == "penalty-off" || mode == "penalty-active" ||
               mode == "penalty-frequency" || mode == "penalty-presence") {
        const bool frequency = mode == "penalty-frequency";
        const bool presence = mode == "penalty-presence";
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            (int32_t) data.size(), mode == "penalty-off" ? 0 : 1,
            frequency || presence ? 1.0f : 2.0f,
            frequency ? 2.0f : 0.0f, presence ? 2.0f : 0.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        llama_sampler_accept(chain, 0);
    } else if (mode == "reasoning-basic" || mode == "reasoning-count" ||
               mode == "reasoning-end") {
        const int budget = mode == "reasoning-basic" ? 0 :
                           mode == "reasoning-count" ? 1 : 4;
        llama_sampler_chain_add(chain, common_reasoning_budget_init(
            nullptr, {llama_tokens{1, 2}}, {llama_tokens{9}}, llama_tokens{7, 8}, budget));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        llama_sampler_accept(chain, 1);
        llama_sampler_accept(chain, 2);
        if (mode == "reasoning-count") llama_sampler_accept(chain, 3);
        if (mode == "reasoning-end") llama_sampler_accept(chain, 9);
    } else if (mode == "infill-eog" || mode == "infill-prefix") {
        const char * vocab_path = std::getenv("LLAMA_VOCAB_GGUF");
        if (!vocab_path) return 2;
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(vocab_path, mp);
        if (!model) return 2;
        const llama_vocab * vocab = llama_model_get_vocab(model);
        std::stringstream spec(argv[2]);
        std::string eog_s, text_s;
        std::getline(spec, eog_s, ':');
        std::getline(spec, text_s, ':');
        if (mode == "infill-eog" && !llama_vocab_is_eog(vocab, std::stoi(eog_s))) return 2;
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(2));
        llama_sampler_chain_add(chain, llama_sampler_init_infill(vocab));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode == "dry-basic" || mode == "dry-single-breaker" ||
               mode == "dry-multi-breaker") {
        const std::vector<std::vector<llama_token>> breakers =
            mode == "dry-single-breaker" ? std::vector<std::vector<llama_token>>{{1}} :
            mode == "dry-multi-breaker" ? std::vector<std::vector<llama_token>>{{1, 2}} :
                                          std::vector<std::vector<llama_token>>{};
        llama_sampler_chain_add(chain, llama_sampler_init_dry_testing(
            1.0f, 2.0f, 2, 64, breakers));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        for (llama_token token : {1, 2, 3, 1, 2, 3}) llama_sampler_accept(chain, token);
    } else if (mode.rfind("dyn:", 0) == 0) {
        std::stringstream spec(mode.substr(4));
        std::string part;
        std::vector<std::string> fields;
        while (std::getline(spec, part, ':')) fields.push_back(part);
        if (fields.size() != 4) return 2;
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(
            std::stof(fields[0]), std::stof(fields[1]), std::stof(fields[2])));
        llama_sampler_chain_add(chain, llama_sampler_init_dist((uint32_t) std::stoul(fields[3])));
    } else if (mode.rfind("adaptive:", 0) == 0) {
        std::stringstream spec(mode.substr(9));
        std::string part;
        std::vector<std::string> fields;
        while (std::getline(spec, part, ':')) fields.push_back(part);
        if (fields.size() != 4) return 2;
        llama_sampler_chain_add(chain, llama_sampler_init_adaptive_p(
            std::stof(fields[0]), std::stof(fields[1]), (uint32_t) std::stoul(fields[2])));
    } else if (mode.rfind("mirostat:", 0) == 0) {
        std::stringstream spec(mode.substr(9));
        std::string part;
        std::vector<std::string> fields;
        while (std::getline(spec, part, ':')) fields.push_back(part);
        if (fields.size() != 6) return 2;
        const int version = std::stoi(fields[0]);
        const float tau = std::stof(fields[1]);
        const float eta = std::stof(fields[2]);
        const uint32_t seed = (uint32_t) std::stoul(fields[3]);
        llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
        if (version == 1) {
            llama_sampler_chain_add(chain, llama_sampler_init_mirostat(
                (int32_t) data.size(), seed, tau, eta, std::stoi(fields[4])));
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(seed, tau, eta));
        }
    } else if (mode == "mirostat-mask") {
        const llama_logit_bias biases[] = {{4, -100.0f}, {5, -INFINITY}};
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(
            (int32_t) data.size(), 2, biases));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
        llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(17, 5.0f, 0.1f));
    } else if (mode.rfind("dist:", 0) == 0) {
        const uint32_t seed = (uint32_t) std::stoul(mode.substr(5));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    } else if (mode.rfind("chain:", 0) == 0) {
        const uint32_t seed = (uint32_t) std::stoul(mode.substr(6));
        const int variant = seed % 4;
        const int top_k[] = {2, 3, 4, 99};
        const float typical[] = {0.7f, 1.0f, 0.8f, 0.9f};
        const float top_p[] = {0.7f, 0.85f, 0.95f, 0.8f};
        const float min_p[] = {0.05f, 0.1f, 0.01f, 0.2f};
        const float temp[] = {0.7f, 0.8f, 0.6f, 1.2f};
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k[variant]));
        llama_sampler_chain_add(chain, llama_sampler_init_typical(typical[variant], 1));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p[variant], 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p[variant], 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temp[variant]));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    } else if (mode.rfind("fuzz-chain:", 0) == 0) {
        std::stringstream spec(mode.substr(11));
        std::string variant_s, seed_s;
        if (!std::getline(spec, variant_s, ':') || !std::getline(spec, seed_s, ':')) return 2;
        const int variant = std::stoi(variant_s) % 12;
        const uint32_t seed = (uint32_t) std::stoul(seed_s);
        const int k = seed % (data.size() + 2);
        const int keep = seed % 3;
        const float top_p[] = {0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.95f};
        const float min_p[] = {0.0f, 0.03f, 0.08f, 0.15f, 0.3f};
        const float typical[] = {0.0f, 0.4f, 0.7f, 0.9f, 1.0f};
        const float sigma[] = {0.25f, 0.5f, 1.0f, 2.0f, 3.0f};
        const float temp[] = {0.1f, 0.3f, 0.7f, 1.4f};
        auto add_top_k = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_top_k(k)); };
        auto add_top_p = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p[seed % 6], keep)); };
        auto add_min_p = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p[seed % 5], keep)); };
        auto add_typical = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_typical(typical[seed % 5], keep)); };
        auto add_sigma = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(sigma[seed % 5])); };
        auto add_temp = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_temp(temp[seed % 4])); };
        auto add_dist = [&]() { llama_sampler_chain_add(chain, llama_sampler_init_dist(seed)); };
        switch (variant) {
            case 0: add_top_k(); add_typical(); add_top_p(); add_min_p(); add_temp(); add_dist(); break;
            case 1: add_top_k(); add_top_p(); add_min_p(); add_temp(); add_dist(); break;
            case 2: add_top_p(); add_top_k(); add_typical(); add_temp(); add_dist(); break;
            case 3: add_sigma(); add_top_k(); add_min_p(); add_temp(); add_dist(); break;
            case 4: add_temp(); add_top_k(); add_typical(); add_top_p(); add_dist(); break;
            case 5: add_typical(); add_sigma(); add_top_p(); add_min_p(); add_temp(); add_dist(); break;
            case 6: add_top_k(); llama_sampler_chain_add(chain, llama_sampler_init_greedy()); break;
            case 7: add_top_p(); add_typical(); llama_sampler_chain_add(chain, llama_sampler_init_greedy()); break;
            case 8: add_min_p(); add_sigma(); add_temp(); add_dist(); break;
            case 9: add_top_p(); add_min_p(); add_top_k(); add_temp(); add_dist(); break;
            case 10: add_top_k(); add_top_p();
                llama_sampler_chain_add(chain, llama_sampler_init_xtc(
                    (seed % 3 == 0) ? 1.0f : 0.4f, 0.08f, keep, seed));
                add_min_p(); add_temp(); add_dist(); break;
            default: llama_sampler_chain_add(chain, llama_sampler_init_penalties(
                    (int32_t) data.size(), 8, 1.2f, 0.3f, 0.2f));
                add_top_k(); add_temp(); add_dist(); break;
        }
    } else if (mode.rfind("default:", 0) == 0) {
        const uint32_t seed = (uint32_t) std::stoul(mode.substr(8));
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            (int32_t) data.size(), 64, 1.0f, 0.0f, 0.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(-1.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(chain, llama_sampler_init_typical(1.0f, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_xtc(0.0f, 0.1f, 0, seed));
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(0.8f, 0.0f, 1.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    } else if (mode.rfind("top-k:", 0) == 0) {
        const int k = std::stoi(mode.substr(6));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(k));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else if (mode.rfind("support-top-p:", 0) == 0) {
        const auto split = mode.find(':', 14);
        const float p = std::stof(mode.substr(14, split - 14));
        const size_t keep = std::stoul(mode.substr(split + 1));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(p, keep));
        support = true;
    } else if (mode.rfind("support-min-p:", 0) == 0) {
        const auto split = mode.find(':', 14);
        const float p = std::stof(mode.substr(14, split - 14));
        const size_t keep = std::stoul(mode.substr(split + 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(p, keep));
        support = true;
    } else if (mode.rfind("support-typical:", 0) == 0) {
        const auto split = mode.find(':', 16);
        const float p = std::stof(mode.substr(16, split - 16));
        const size_t keep = std::stoul(mode.substr(split + 1));
        llama_sampler_chain_add(chain, llama_sampler_init_typical(p, keep));
        support = true;
    } else if (mode.rfind("support-temp:", 0) == 0) {
        const float temp = std::stof(mode.substr(13));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
        support = true;
    } else if (mode.rfind("support-dyn:", 0) == 0) {
        std::stringstream spec(mode.substr(12));
        std::string part;
        std::vector<std::string> fields;
        while (std::getline(spec, part, ':')) fields.push_back(part);
        if (fields.size() != 3) return 2;
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(
            std::stof(fields[0]), std::stof(fields[1]), std::stof(fields[2])));
        support = true;
    } else if (mode.rfind("support-sigma:", 0) == 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(std::stof(mode.substr(14))));
        support = true;
    } else if (mode.rfind("support-xtc:", 0) == 0) {
        std::stringstream spec(mode.substr(12));
        std::string part;
        std::vector<std::string> fields;
        while (std::getline(spec, part, ':')) fields.push_back(part);
        if (fields.size() != 4) return 2;
        llama_sampler_chain_add(chain, llama_sampler_init_xtc(
            std::stof(fields[0]), std::stof(fields[1]), std::stoul(fields[2]),
            (uint32_t) std::stoul(fields[3])));
        support = true;
    } else {
        llama_sampler_free(chain);
        return 2;
    }
    if (mode.rfind("fuzz-chain:11:", 0) == 0) {
        const uint32_t seed = (uint32_t) std::stoul(mode.substr(14));
        const size_t count = seed % 3 + 1;
        for (size_t i = 0; i < count; ++i) {
            llama_sampler_accept(chain, (llama_token) ((seed + i * 7) % data.size()));
        }
    }
    llama_token_data_array candidates{data.data(), data.size(), -1, false};
    if (mode.rfind("adaptive:", 0) == 0) {
        const auto split = mode.rfind(':');
        const size_t steps = std::stoul(mode.substr(split + 1));
        for (size_t step = 0; step < steps; ++step) {
            std::vector<llama_token_data> step_data = data;
            llama_token_data_array step_candidates{step_data.data(), step_data.size(), -1, false};
            llama_sampler_apply(chain, &step_candidates);
            if (step_candidates.selected < 0) return 3;
            if (step) std::cout << ',';
            const llama_token token = step_candidates.data[step_candidates.selected].id;
            std::cout << token;
            llama_sampler_accept(chain, token);
        }
        std::cout << '\n';
        llama_sampler_free(chain);
        return 0;
    }
    if (mode.rfind("mirostat:", 0) == 0) {
        const auto split = mode.rfind(':');
        const size_t steps = std::stoul(mode.substr(split + 1));
        for (size_t step = 0; step < steps; ++step) {
            std::vector<llama_token_data> step_data = data;
            llama_token_data_array step_candidates{step_data.data(), step_data.size(), -1, false};
            llama_sampler_apply(chain, &step_candidates);
            if (step_candidates.selected < 0) return 3;
            if (step) std::cout << ',';
            std::cout << step_candidates.data[step_candidates.selected].id;
        }
        std::cout << '\n';
        llama_sampler_free(chain);
        return 0;
    }
    llama_sampler_apply(chain, &candidates);
    if (support) {
        bool first = true;
        for (size_t i = 0; i < candidates.size; ++i) {
            if (!std::isfinite(candidates.data[i].logit)) continue;
            if (!first) std::cout << ',';
            std::cout << candidates.data[i].id;
            first = false;
        }
        std::cout << '\n';
        llama_sampler_free(chain);
        return 0;
    }
    if (candidates.selected < 0 || (size_t) candidates.selected >= candidates.size) {
        llama_sampler_free(chain);
        return 3;
    }
    std::cout << candidates.data[candidates.selected].id << '\n';
    llama_sampler_free(chain);
    if (model) llama_model_free(model);
}
