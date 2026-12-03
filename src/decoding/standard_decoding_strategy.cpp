// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "decoding/standard_decoding_strategy.h"

#include "generator/generators.h"
#include "logging.h"
#include "search.h"
#include "models/model.h"
#include "models/io/logits.h"
#include <cmath>
#include "constrained_logits_processor.h"

namespace Generators {

void RunStandardDecodingStep(Generator& g) {
  if (g.search_->GetSequenceLength() == 0 && !g.computed_logits_)
    throw std::runtime_error(
        "GenerateNextToken called with no prior state. Please call AppendTokens, SetLogits, or "
        "SetInputs before calling GenerateNextToken.");

#ifdef OGA_AMDGPU_COMPACT_SAMPLING
  const auto& policy = g.search_->params_->search;
  if (g.amdgpu_compact_sampling_ && !g.computed_logits_ && !g.guidance_logits_processor_ &&
      g.sampling_method_ != Generator::SamplingMethod::kTopP &&
      !g_log.enabled && g.last_action_ == Generator::Action::generated &&
      policy.batch_size == 1 && policy.num_beams == 1 && policy.repetition_penalty == 1.0f &&
      policy.no_repeat_ngram_size == 0 && g.search_->GetSequenceLength() >= policy.min_length) {
    const int k = g.sampling_method_ == Generator::SamplingMethod::kGreedy ? 1 : policy.top_k;
    auto* logits = g.state_->GetCompactSamplingLogits();
    const bool supported_temperature = k == 1 || (policy.temperature > 0 && std::isfinite(policy.temperature));
    if (k >= 1 && k < 32 && k < g.model_->config_->model.vocab_size && supported_temperature &&
        std::isfinite(policy.top_p) && logits && logits->BeginCompact()) {
      struct Reset { Logits& logits; ~Reset() { logits.EndCompact(); } } reset{*logits};
      auto token = g.search_->GetNextTokens();
      g.state_->Run(g.search_->GetSequenceLength(), token, g.search_->GetNextIndices());
      g.search_->CommitToken(logits->SelectCompact(k,policy.top_p,policy.temperature,g.rng_));
      return;
    }
  }
#endif
  if (!g.computed_logits_) {
    auto next_tokens = g.search_->GetNextTokens();
    if (g.last_action_ == Generator::Action::rewound)
      g.search_->AppendTokens(next_tokens);
    g.ComputeLogits(next_tokens);
  }
  if (g.guidance_logits_processor_) {
    auto logits = g.GetLogits();
    g.guidance_logits_processor_->ProcessLogits(logits);
  }
  g.computed_logits_ = false;
  auto& search = g.search_->params_->search;
  g.search_->ApplyMinLength(search.min_length);
  g.search_->ApplyRepetitionPenalty(search.repetition_penalty);
  g.search_->ApplyNoRepeatNgram(search.no_repeat_ngram_size);

  if (g_log.enabled && g_log.generate_next_token) {
    auto& stream = Log("generate_next_token");
    stream << SGR::Fg_Green << "do_sample: " << SGR::Reset << search.do_sample << ' '
           << SGR::Fg_Green << "top_k: " << SGR::Reset << search.top_k << ' '
           << SGR::Fg_Green << "top_p: " << SGR::Reset << search.top_p << ' '
           << SGR::Fg_Green << "temperature: " << SGR::Reset << search.temperature << ' '
           << SGR::Fg_Cyan << "sequence length: " << SGR::Reset << g.search_->GetSequenceLength()
           << std::endl;
  }

  g.last_action_ = Generator::Action::generated;
  switch (g.sampling_method_) {
    case Generator::SamplingMethod::kGreedy:
      g.search_->SelectTop();
      return;
    case Generator::SamplingMethod::kTopKTopP:
      g.search_->SampleTopKTopP(search.top_k, search.top_p, search.temperature, g.rng_);
      return;
    case Generator::SamplingMethod::kTopK:
      g.search_->SampleTopK(search.top_k, search.temperature, g.rng_);
      return;
    case Generator::SamplingMethod::kTopP:
      g.search_->SampleTopP(search.top_p, search.temperature, g.rng_);
      return;
    default:
      throw std::runtime_error("Unknown sampling method");
  }
}

void StandardDecodingStrategy::Step(Generator& g) {
  // Phi3 models switch rope factors at a threshold token; recompute position
  // IDs and KV cache by rewinding and re-appending the sequence.
  if (g.phi3_rope_threshold_ != 0 && g.search_->GetSequenceLength() == g.phi3_rope_threshold_) {
    auto current_seq = cpu_span<int32_t>(g.GetSequence(0).CopyDeviceToCpu());
    {
      [[maybe_unused]] auto suppress_telemetry_append_tracking =
          g.generation_telemetry_.SuppressAppendTracking();
      g.RewindToLength(0);
      g.AppendTokens(current_seq);
    }
  }
  RunStandardDecodingStep(g);
}

}  // namespace Generators
