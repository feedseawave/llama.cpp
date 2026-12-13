#include "diffusion.h"

#include "common.h"

#include "log.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <utility>
#include <vector>

static float calculate_confidence(const llama_token_data_array & cur_p,
                                  diffusion_algorithm            algorithm,
                                  std::mt19937 &                 rng) {
    switch (algorithm) {
        case DIFFUSION_ALGORITHM_CONFIDENCE_BASED:
            return cur_p.data[cur_p.selected].p;  // Selected token probability

        case DIFFUSION_ALGORITHM_ENTROPY_BASED:
            {
                float       entropy = 0.0f;
                const float epsilon = 1e-10f;
                for (size_t i = 0; i < cur_p.size; i++) {
                    float prob = cur_p.data[i].p;
                    entropy += prob * logf(prob + epsilon);
                }
                return -entropy;  // Higher entropy = lower confidence
            }

        case DIFFUSION_ALGORITHM_MARGIN_BASED:
            return (cur_p.size > 1) ? cur_p.data[0].p - cur_p.data[1].p : cur_p.data[0].p;

        case DIFFUSION_ALGORITHM_RANDOM:
            {
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                return uniform(rng);  // Random confidence
            }

        case DIFFUSION_ALGORITHM_ORIGIN:
            return cur_p.data[cur_p.selected].p;

        default:
            return 0.0f;
    }
}

// Unified transfer count calculation function
static int32_t calculate_transfer_count(int32_t                      step,
                                        int32_t                      total_steps,
                                        int32_t                      remaining_masked,
                                        diffusion_transfer_schedule  schedule,
                                        float                        eps,
                                        const std::vector<int32_t> & num_transfer_tokens = {}) {
    switch (schedule) {
        case DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED:
            {
                float t          = 1.0f - (float) step / total_steps * (1.0f - eps);
                float s          = 1.0f - (float) (step + 1) / total_steps * (1.0f - eps);
                float p_transfer = (step < total_steps - 1) ? (1.0f - s / t) : 1.0f;
                return (int32_t) (remaining_masked * p_transfer);
            }

        case DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED:
            if (!num_transfer_tokens.empty() && step < (int32_t) num_transfer_tokens.size()) {
                return num_transfer_tokens[step];
            }
            return remaining_masked / (total_steps - step);  // Fallback

        default:
            return remaining_masked / (total_steps - step);
    }
}

static void add_gumbel_noise(float * logits, int32_t n_vocab, float temperature, std::mt19937 & rng) {
    if (temperature == 0.0f) {
        return;
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int32_t i = 0; i < n_vocab; i++) {
        double noise        = uniform(rng);
        // Prevent log(0)
        noise               = std::max(noise, 1e-20);
        double gumbel_noise = std::pow(-std::log(noise), temperature);
        logits[i]           = std::exp(logits[i]) / gumbel_noise;
    }
}

static std::vector<int32_t> get_num_transfer_tokens(int32_t mask_count, int32_t steps) {
    std::vector<int32_t> num_transfer_tokens(steps);

    int32_t base      = mask_count / steps;
    int32_t remainder = mask_count % steps;

    for (int32_t i = 0; i < steps; i++) {
        num_transfer_tokens[i] = base + (i < remainder ? 1 : 0);
    }

    return num_transfer_tokens;
}

static float compute_logits_entropy_and_argmax(const float * logits,
                                               int32_t       n_vocab,
                                               llama_token   mask_token_id,
                                               llama_token * best_id_out) {
    if (n_vocab <= 0) {
        if (best_id_out) {
            *best_id_out = 0;
        }
        return 0.0f;
    }

    float       max_logit    = -INFINITY;
    float       best_nonmask = -INFINITY;
    llama_token best_id      = 0;

    if (best_id_out) {
        for (int32_t v = 0; v < n_vocab; v++) {
            const float x = logits[v];
            if (x > max_logit) {
                max_logit = x;
            }
            if (v != mask_token_id && x > best_nonmask) {
                best_nonmask = x;
                best_id      = v;
            }
        }
        *best_id_out = best_id;
    } else {
        max_logit = logits[0];
        for (int32_t v = 1; v < n_vocab; v++) {
            if (logits[v] > max_logit) {
                max_logit = logits[v];
            }
        }
    }

    const float cutoff = max_logit - 25.0f;
    double sum_exp     = 0.0;
    double sum_w_log   = 0.0;
    for (int32_t v = 0; v < n_vocab; v++) {
        const float x = logits[v];
        if (x < cutoff) {
            continue;
        }
        const float  d = x - max_logit;
        const double e = (double) expf(d);
        sum_exp   += e;
        sum_w_log += e * (double) d;
    }

    if (sum_exp <= 0.0) {
        return 0.0f;
    }

    return (float) (std::log(sum_exp) - sum_w_log / sum_exp);
}

// WeDLM causal streaming parallel decoding with topological reordering and prefix KV-cache reuse.
static void wedlm_streaming_generate(llama_context *          ctx,
                                     const llama_token *      input_tokens,
                                     llama_token *            output_tokens,
                                     int32_t                  n_input,
                                     const diffusion_params & params,
                                     int32_t &                n_generated) {
    n_generated = 0;
    if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input) {
        return;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_memory_t      mem   = llama_get_memory(ctx);
    if (!mem) {
        LOG_ERR("%s: causal streaming diffusion requires a KV cache\n", __func__);
        return;
    }

    const int32_t n_vocab        = llama_vocab_n_tokens(vocab);
    const int32_t n_batch_max    = (int32_t) llama_n_batch(ctx);
    const int32_t n_ubatch_max   = (int32_t) llama_n_ubatch(ctx);
    const int32_t max_new_tokens = params.max_length - n_input;

    int32_t window_size = params.block_length > 0 ? params.block_length : 16;
    window_size = std::min(window_size, max_new_tokens);
    // Keep window_size <= n_ubatch/2 so refilled window (at most 2*window_size) stays in one ubatch
    window_size = std::min(window_size, std::max(1, n_ubatch_max / 2));

    llama_set_causal_attn(ctx, true);
    llama_memory_clear(mem, true);

    std::copy(input_tokens, input_tokens + n_input, output_tokens);

    llama_sampler * sampler = nullptr;
    if (params.temperature > 0.0f) {
        sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (params.top_k > 0) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed));
    }

    std::vector<llama_token_data> candidates;
    if (sampler) {
        candidates.resize(n_vocab);
    }

    common_batch batch(ctx);

    const int64_t time_prefill_start = ggml_time_us();

    // 1. Prefill prompt once into the KV cache
    for (int32_t offset = 0; offset < n_input; offset += n_batch_max) {
        const int32_t chunk = std::min(n_batch_max, n_input - offset);
        batch.clear();
        for (int32_t i = 0; i < chunk; i++) {
            const int32_t pos = offset + i;
            batch.add(input_tokens[pos], pos, 0, pos == n_input - 1);
        }
        int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_ERR("%s: failed to prefill prompt, ret = %d\n", __func__, ret);
            if (sampler) {
                llama_sampler_free(sampler);
            }
            return;
        }
    }

    const int64_t time_decode_start = ggml_time_us();

    // 2. Initialize sliding window with mask tokens
    std::vector<llama_token> window_tokens(window_size, params.mask_token_id);
    std::vector<uint8_t>     window_is_mask(window_size, 1);

    std::vector<int32_t>     non_mask_idx;
    std::vector<int32_t>     mask_idx;
    std::vector<int32_t>     remaining_mask_indices;
    std::vector<float>       adjusted_entropies;
    std::vector<llama_token> sampled_tokens;
    std::vector<int32_t>       fill_indices;
    std::vector<llama_token>   preview_tokens;
    std::vector<const float *> mask_logits_ptrs;

    int32_t current_seq_len     = n_input;
    int32_t n_generated_new     = 0;
    int32_t total_steps         = 0;
    int32_t total_filled_tokens = 0;
    int64_t total_sampling_time = 0;
    bool    finished            = false;

    while (!finished && !window_tokens.empty()) {
        // Count contiguous already-filled tokens at the front of the window
        int32_t prefix_len = 0;
        while (prefix_len < (int32_t) window_is_mask.size() && !window_is_mask[prefix_len]) {
            prefix_len++;
        }

        // Fast exit if leading committed tokens already hit EOG or finish the entire generation budget
        bool prefix_hits_end = false;
        for (int32_t i = 0; i < prefix_len; i++) {
            if (llama_vocab_is_eog(vocab, window_tokens[i]) || n_generated_new + i + 1 >= max_new_tokens) {
                prefix_hits_end = true;
                break;
            }
        }
        if (prefix_hits_end) {
            for (int32_t i = 0; i < prefix_len; i++) {
                llama_token tok = window_tokens[i];
                if (llama_vocab_is_eog(vocab, tok)) {
                    finished = true;
                    break;
                }
                output_tokens[current_seq_len++] = tok;
                n_generated_new++;
                if (n_generated_new >= max_new_tokens) {
                    finished = true;
                    break;
                }
            }
            break;
        }

        // Refill mask tokens at the tail of the window before forwarding so front tokens get their KV cached
        if (prefix_len > 0) {
            const int32_t remaining_budget = max_new_tokens - (n_generated_new + (int32_t) window_tokens.size());
            const int32_t ubatch_headroom  = n_ubatch_max - (int32_t) window_tokens.size();
            const int32_t refill_count     = std::min({ prefix_len, remaining_budget, ubatch_headroom });
            if (refill_count > 0) {
                window_tokens.insert(window_tokens.end(), refill_count, params.mask_token_id);
                window_is_mask.insert(window_is_mask.end(), refill_count, 1);
            }
        }

        // Topological reordering: non-mask tokens first (prefix tokens lead in exact causal order), then masks
        non_mask_idx.clear();
        mask_idx.clear();
        for (int32_t k = 0; k < (int32_t) window_tokens.size(); k++) {
            if (!window_is_mask[k]) {
                non_mask_idx.push_back(k);
            } else {
                mask_idx.push_back(k);
            }
        }

        batch.clear();
        for (int32_t k : non_mask_idx) {
            batch.add(window_tokens[k], current_seq_len + k, 0, false);
        }
        for (int32_t k : mask_idx) {
            batch.add(window_tokens[k], current_seq_len + k, 0, true);
        }

        int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_ERR("%s: failed to decode window at step %d, ret = %d\n", __func__, total_steps, ret);
            break;
        }

        // Commit the leading prefix_len tokens (their KV entries are now stored at [old_seq_len, old_seq_len + prefix_len))
        for (int32_t i = 0; i < prefix_len; i++) {
            llama_token tok = window_tokens[i];
            if (llama_vocab_is_eog(vocab, tok)) {
                finished = true;
                break;
            }
            output_tokens[current_seq_len++] = tok;
            n_generated_new++;
            if (n_generated_new >= max_new_tokens) {
                finished = true;
                break;
            }
        }

        // Keep committed KV [0, current_seq_len) and evict all uncommitted temporary window entries
        llama_memory_seq_rm(mem, 0, current_seq_len, -1);

        if (finished) {
            window_tokens.clear();
            window_is_mask.clear();
            break;
        }

        if (prefix_len > 0) {
            window_tokens.erase(window_tokens.begin(), window_tokens.begin() + prefix_len);
            window_is_mask.erase(window_is_mask.begin(), window_is_mask.begin() + prefix_len);
        }

        // Sample and select mask positions to fill using WeDLM entropy + position penalty
        const int64_t time_start_sampling = ggml_time_us();

        const int32_t n_non_mask = (int32_t) non_mask_idx.size();
        const int32_t n_masks    = (int32_t) mask_idx.size();

        if (n_masks > 0) {
            remaining_mask_indices.resize(n_masks);
            adjusted_entropies.resize(n_masks);
            sampled_tokens.resize(n_masks);

            for (int32_t m = 0; m < n_masks; m++) {
                remaining_mask_indices[m] = mask_idx[m] - prefix_len;
            }
            const int32_t base_mask_pos = remaining_mask_indices[0];

            mask_logits_ptrs.resize(n_masks);
            for (int32_t m = 0; m < n_masks; m++) {
                const float * pos_logits = llama_get_logits_ith(ctx, n_non_mask + m);
                if (!pos_logits) {
                    LOG_ERR("%s: failed to get logits for mask %d at step %d\n", __func__, m, total_steps);
                    finished = true;
                    break;
                }
                mask_logits_ptrs[m] = pos_logits;
            }

            if (finished) {
                break;
            }

            const int32_t n_threads = std::max(1, llama_n_threads_batch(ctx));
            const int32_t n_workers = std::min({ n_masks, n_threads, 8 });

            auto compute_range = [&](int32_t worker_id) {
                for (int32_t m = worker_id; m < n_masks; m += n_workers) {
                    const float entropy = compute_logits_entropy_and_argmax(
                        mask_logits_ptrs[m], n_vocab, params.mask_token_id, sampler ? nullptr : &sampled_tokens[m]);
                    const float dist = (float) (remaining_mask_indices[m] - base_mask_pos);
                    adjusted_entropies[m] = entropy + dist * params.pos_penalty_factor;
                }
            };

            if (n_workers > 1) {
                std::vector<std::thread> workers;
                workers.reserve(n_workers - 1);
                for (int32_t t = 1; t < n_workers; t++) {
                    workers.emplace_back(compute_range, t);
                }
                compute_range(0);
                for (auto & th : workers) {
                    th.join();
                }
            } else {
                compute_range(0);
            }

            if (sampler) {
                for (int32_t m = 0; m < n_masks; m++) {
                    const float * pos_logits = mask_logits_ptrs[m];
                    for (int32_t v = 0; v < n_vocab; v++) {
                        candidates[v].id    = v;
                        candidates[v].logit = (v == params.mask_token_id) ? -INFINITY : pos_logits[v];
                        candidates[v].p     = 0.0f;
                    }
                    llama_token_data_array cur_p = {
                        candidates.data(),
                        candidates.size(),
                        -1,
                        false,
                    };
                    llama_sampler_apply(sampler, &cur_p);
                    sampled_tokens[m] = cur_p.data[cur_p.selected].id;
                }
            }

            fill_indices.clear();
            if (params.entropy_threshold >= 0.0f) {
                for (int32_t m = 0; m < n_masks; m++) {
                    if (adjusted_entropies[m] < params.entropy_threshold) {
                        fill_indices.push_back(m);
                    }
                }
            }

            if (fill_indices.empty()) {
                int32_t best_m = 0;
                for (int32_t m = 1; m < n_masks; m++) {
                    if (adjusted_entropies[m] < adjusted_entropies[best_m]) {
                        best_m = m;
                    }
                }
                fill_indices.push_back(best_m);
            }

            for (int32_t m : fill_indices) {
                const int32_t target_pos = remaining_mask_indices[m];
                window_tokens[target_pos]  = sampled_tokens[m];
                window_is_mask[target_pos] = 0;
            }

            total_filled_tokens += (int32_t) fill_indices.size();
        }

        total_sampling_time += ggml_time_us() - time_start_sampling;
        total_steps++;

        if (params.step_callback) {
            preview_tokens.clear();
            preview_tokens.insert(preview_tokens.end(), output_tokens, output_tokens + current_seq_len);
            preview_tokens.insert(preview_tokens.end(), window_tokens.begin(), window_tokens.end());
            if (!params.step_callback(n_generated_new, max_new_tokens, preview_tokens.data(),
                                      (int32_t) preview_tokens.size(), params.step_callback_user_data)) {
                break;
            }
        }
    }

    const int64_t time_end         = ggml_time_us();
    const double  prefill_ms       = (time_decode_start - time_prefill_start) / 1000.0;
    const double  decode_ms        = (time_end - time_decode_start) / 1000.0;
    const double  tokens_per_step  = total_steps > 0 ? (double) total_filled_tokens / total_steps : 0.0;
    const double  tokens_per_sec   = decode_ms > 0.0 ? (double) n_generated_new / (decode_ms / 1000.0) : 0.0;

    LOG_INF("\nprefill: %0.2fms (%d tokens), decode: %0.2fms (%d tokens, %d steps, %.2f tok/step, %.2f tok/s, sampling: %0.2fms/step)\n",
            prefill_ms,
            n_input,
            decode_ms,
            n_generated_new,
            total_steps,
            tokens_per_step,
            tokens_per_sec,
            total_steps > 0 ? (total_sampling_time / 1000.0 / total_steps) : 0.0);

    if (sampler) {
        llama_sampler_free(sampler);
    }

    n_generated = current_seq_len;
}

void diffusion_generate(llama_context *          ctx,
                        const llama_token *      input_tokens,
                        llama_token *            output_tokens,
                        int32_t                  n_input,
                        const diffusion_params & params,
                        int32_t &                n_generated) {
    if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_STREAMING) {
        wedlm_streaming_generate(ctx, input_tokens, output_tokens, n_input, params, n_generated);
        return;
    }

    n_generated = 0;
    if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input) {
        return;
    }

    const llama_model * model = llama_get_model(ctx);

    // Initialize with input and pad with mask tokens
    std::copy(input_tokens, input_tokens + n_input, output_tokens);
    std::fill(output_tokens + n_input, output_tokens + params.max_length, params.mask_token_id);

    std::mt19937 rng(params.seed);

    llama_set_causal_attn(ctx, false);

    int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token_data> candidates(n_vocab);
    std::vector<llama_token_data> conf_candidates;
    conf_candidates.reserve(params.max_length);
    std::vector<int32_t> mask_positions;
    mask_positions.reserve(params.max_length);

    // Setup sampler chain
    struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.top_k > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
    }
    if (params.top_p < 1.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
    }
    if (params.temperature > 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed));

    struct llama_sampler * dist_sampler = llama_sampler_init_dist(params.seed);

    common_batch batch(ctx);

    // Pre-allocate buffers for CFG if needed
    int32_t                  logits_size = n_vocab * params.max_length;
    std::vector<float>       cond_logits_buffer;
    std::vector<llama_token> un_x_buffer;
    if (params.cfg_scale > 0.0f) {
        cond_logits_buffer.resize(logits_size);
        un_x_buffer.resize(params.max_length);
    }

    // For block-based processing
    std::vector<int32_t> num_transfer_tokens;
    int32_t              num_blocks      = 1;
    int32_t              steps_per_block = params.steps;

    if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
        GGML_ASSERT(params.max_length % params.block_length == 0);
        num_blocks = params.max_length / params.block_length;
        GGML_ASSERT(params.steps % num_blocks == 0);
        steps_per_block = params.steps / num_blocks;
    }

    std::vector<float> confidence(params.max_length);

    int64_t total_sampling_time = 0;
    int64_t total_time          = 0;
    int64_t time_start          = ggml_time_us();

    for (int block_num = 0; block_num < num_blocks; block_num++) {
        int32_t block_start = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ? n_input + block_num * params.block_length : 0;
        int32_t block_end   = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ?
                                  std::min(n_input + (block_num + 1) * params.block_length, params.max_length) :
                                  params.max_length;

        // Count masked tokens in current block for block-based processing
        if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
            int32_t block_mask_count = 0;
            for (int i = block_start; i < block_end; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    block_mask_count++;
                }
            }
            num_transfer_tokens = get_num_transfer_tokens(block_mask_count, steps_per_block);
        }

        for (int32_t step = 0; step < steps_per_block; step++) {
            int32_t global_step = block_num * steps_per_block + step;

            if (params.step_callback) {
                if (!params.step_callback(
                        global_step, params.steps, output_tokens, params.max_length, params.step_callback_user_data)) {
                    break;
                }
            }

            // Setup batch
            batch.clear();
            for (int32_t i = 0; i < params.max_length; i++) {
                batch.add(output_tokens[i], i, 0, true);
            }

            float * logits = nullptr;

            if (params.cfg_scale > 0.0f) {
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate conditional");
                    break;
                }
                float * cond_logits_ptr = llama_get_logits(ctx);
                std::memcpy(cond_logits_buffer.data(), cond_logits_ptr, logits_size * sizeof(float));

                // Unconditional generation (mask input)
                std::copy(output_tokens, output_tokens + params.max_length, un_x_buffer.begin());
                for (int32_t i = 0; i < n_input; i++) {
                    un_x_buffer[i] = params.mask_token_id;
                }

                batch.clear();
                for (int32_t i = 0; i < params.max_length; i++) {
                    batch.add(un_x_buffer[i], i, 0, true);
                }
                ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate unconditional");
                    break;
                }
                float * uncond_logits = llama_get_logits(ctx);

                // Apply CFG
                for (int32_t i = 0; i < logits_size; i++) {
                    cond_logits_buffer[i] =
                        uncond_logits[i] + (params.cfg_scale + 1.0f) * (cond_logits_buffer[i] - uncond_logits[i]);
                }
                logits = cond_logits_buffer.data();
            } else {
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("%s: failed to decode at step %d, ret = %d\n", __func__, global_step, ret);
                    break;
                }
                logits = llama_get_logits(ctx);
            }

            if (!logits) {
                LOG_ERR("%s: failed to get logits at step %d\n", __func__, global_step);
                break;
            }

            auto get_logits_for_pos = [&](int32_t pos) -> const float * {
                if (params.shift_logits) {
                    return pos == 0 ? logits : logits + (pos - 1) * n_vocab;
                }
                return logits + pos * n_vocab;
            };

            int64_t time_start_sampling = ggml_time_us();

            mask_positions.clear();
            for (int32_t i = 0; i < params.max_length; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    // For block-based, only consider current block
                    if (params.schedule != DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED || (i >= block_start && i < block_end)) {
                        mask_positions.push_back(i);
                    }
                }
            }

            if (mask_positions.empty()) {
                break;
            }

            if (params.add_gumbel_noise && params.temperature > 0.0f) {
                add_gumbel_noise(logits, n_vocab, params.temperature, rng);
            }

            if (params.algorithm == DIFFUSION_ALGORITHM_ORIGIN) {
                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);
                float p_transfer = (float) transfer_count / mask_positions.size();

                for (int32_t pos : mask_positions) {
                    if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < p_transfer) {
                        const float * pos_logits = get_logits_for_pos(pos);
                        for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                            candidates[token_id].id    = token_id;
                            candidates[token_id].logit = pos_logits[token_id];
                            candidates[token_id].p     = 0.0f;
                        }

                        llama_token_data_array cur_p = {
                            candidates.data(),
                            (size_t) n_vocab,
                            -1,
                            false,
                        };

                        llama_sampler_apply(sampler, &cur_p);
                        output_tokens[pos] = cur_p.data[cur_p.selected].id;
                    }
                }
            } else {
                std::vector<std::pair<float, int32_t>> confidences;
                std::vector<llama_token>               sampled_tokens(mask_positions.size());

                for (size_t i = 0; i < mask_positions.size(); i++) {
                    int32_t       pos        = mask_positions[i];
                    const float * pos_logits = get_logits_for_pos(pos);

                    for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                        candidates[token_id].logit = pos_logits[token_id];
                        candidates[token_id].p     = 0.0f;
                        candidates[token_id].id    = token_id;
                    }

                    llama_token_data_array cur_p = {
                        candidates.data(),
                        candidates.size(),
                        -1,
                        false,
                    };

                    llama_sampler_apply(sampler, &cur_p);
                    llama_token sampled_token = cur_p.data[cur_p.selected].id;

                    float conf = calculate_confidence(cur_p, params.algorithm, rng);

                    sampled_tokens[i] = sampled_token;
                    confidences.emplace_back(conf, i);
                }

                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);

                if (transfer_count > 0) {
                    if (params.alg_temp == 0.0f) {
                        std::partial_sort(confidences.begin(),
                                          confidences.begin() + std::min(transfer_count, (int32_t) confidences.size()),
                                          confidences.end(),
                                          [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                                              if (a.first != b.first) {
                                                  return a.first > b.first;
                                              }
                                              return a.second < b.second;
                                          });

                        for (int32_t i = 0; i < std::min(transfer_count, (int32_t) confidences.size()); i++) {
                            int32_t mask_idx   = confidences[i].second;
                            int32_t pos        = mask_positions[mask_idx];
                            output_tokens[pos] = sampled_tokens[mask_idx];
                        }
                    } else {
                        conf_candidates.clear();
                        for (size_t i = 0; i < confidences.size(); i++) {
                            float conf_logit = confidences[i].first / params.alg_temp;
                            conf_candidates.emplace_back(llama_token_data{ (int32_t) i, conf_logit, 0.0f });
                        }

                        llama_token_data_array conf_array = {
                            conf_candidates.data(),
                            conf_candidates.size(),
                            -1,
                            false,
                        };

                        for (int32_t i = 0; i < std::min(transfer_count, (int32_t) confidences.size()); i++) {
                            llama_sampler_apply(dist_sampler, &conf_array);
                            int32_t selected_idx = conf_array.selected;
                            int32_t mask_idx     = selected_idx;
                            int32_t pos          = mask_positions[mask_idx];
                            output_tokens[pos]   = sampled_tokens[mask_idx];

                            conf_candidates[selected_idx].p = 0.0f;
                            conf_array.selected             = -1;
                        }
                    }
                }
            }

            int64_t time_end_sampling = ggml_time_us();
            total_sampling_time += time_end_sampling - time_start_sampling;
        }
    }

    int64_t time_end = ggml_time_us();
    total_time += time_end - time_start;

    LOG_INF("\ntotal time: %0.2fms, time per step: %0.2fms, sampling time per step: %0.2fms\n",
            total_time / 1000.0,
            total_time / 1000.0 / params.steps,
            total_sampling_time / 1000.0 / params.steps);

    llama_sampler_free(sampler);
    llama_sampler_free(dist_sampler);

    n_generated = params.max_length;
}
