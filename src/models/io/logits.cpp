// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#include "generator/generators.h"
#include "models/model.h"
#include "models/io/logits.h"
#include "ep/openvino/interface.h"
#include "sampling_distribution.h"
#ifdef OGA_AMDGPU_COMPACT_SAMPLING
extern "C" __declspec(dllimport) bool OgaCompactSupported();
extern "C" __declspec(dllimport) size_t OgaCompactScratch(int64_t vocab, int k);
extern "C" __declspec(dllimport) int OgaCompactPick(const void*, int64_t, int, float, float, double, void*, size_t, int32_t*);
#endif

namespace Generators {

Logits::Logits(State& state)
    : state_{state},
      shape_{static_cast<int64_t>(state_.params_->BatchBeamSize()), 0, model_.config_->model.vocab_size},
      type_{model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.logits)} {
  output_raw_ = std::make_unique<Tensor>(model_.p_device_logits_, type_);

  input_sequence_lengths.resize(state_.params_->search.batch_size);

  if (IsOpenVINOStatefulModel(state.model_) || state.model_.IsPruned()) {
    // In the case of OpenVINO stateful models, or any model whose ONNX graph
    // has been patched to only output last-token logits (logits dim[1]==1), they only return the
    // sliced logits needed for sampling. For example, given 43 prompt tokens, instead of returning
    // logits of the shape:  [1,43,<vocab_size>]
    // they will have shape: [1, 1,<vocab_size>].
    if (g_log.enabled)
      Log("info", "Logits: Using Trimmed Prefill Logits");

    trimmed_prefill_logits_ = true;
  }
}

#ifdef OGA_AMDGPU_COMPACT_SAMPLING
bool Logits::BeginCompact() {
  if (model_.p_device_->GetType() != DeviceType::AMDGPU || shape_[0] != 1 ||
      type_ != Ort::TypeToTensorType<Ort::Float16_t>)
    return false;
  if (!compact_raw_) {
    // AMDGPU can also select non-HIP backends with opaque device buffers.
    const auto& providers = model_.config_->model.decoder.session_options.provider_options;
    const bool hip_profile = std::any_of(providers.begin(), providers.end(), [](const auto& provider) {
      return provider.name == "AMDGPU" &&
             std::any_of(provider.options.begin(), provider.options.end(), [](const auto& kv) {
               return kv.first == "profile" && kv.second == "hip";
             });
    });
    if (!hip_profile || !OgaCompactSupported()) return false;
    compact_raw_ = std::make_unique<Tensor>(model_.p_device_, type_);
    compact_raw_->CreateTensor(std::array<int64_t,3>{1,1,shape_[2]});
  }
  selecting_compact_ = true;
  return true;
}

int32_t Logits::SelectCompact(int k, float top_p, float temperature, std::mt19937& rng) {
  const size_t bytes = OgaCompactScratch(shape_[2],k);
  if (bytes > compact_workspace_size_) {
    compact_workspace_ = std::make_unique<Tensor>(model_.p_device_, Ort::TypeToTensorType<uint8_t>);
    compact_workspace_->CreateTensor(std::array<int64_t,1>{static_cast<int64_t>(bytes)});
    compact_workspace_size_ = bytes;
  }
  int32_t token;
  auto trial_rng = rng;
  double draw = k == 1 ? 0.0 : std::generate_canonical<double,53>(trial_rng);
  if (OgaCompactPick(compact_raw_->GetOrtTensor()->GetTensorMutableRawData(), shape_[2], k,
                     top_p, temperature, draw, compact_workspace_->GetOrtTensor()->GetTensorMutableRawData(),
                     compact_workspace_size_, &token) != 0)
    throw std::runtime_error("AMDGPU compact token selection failed");
  if (token < 0) {
    // Preserve the CPU sampler's tied cutoff membership.
    auto values = compact_raw_->GetDeviceSpan<uint16_t>();
    auto cpu = values.CopyDeviceToCpu();
    std::vector<float> scores(cpu.size());
    ConvertFloat16ToFloat32(cpu.data(),scores.data(),scores.size());
    SampledCategorical dist;
    ComputeSampledCategorical(scores,k,top_p,temperature,dist);
    return SampleCategoricalToken(dist.indices,dist.probs,rng);
  }
  rng = trial_rng;
  return token;
}
#endif

DeviceSpan<float> Logits::Get() {
  if (selecting_compact_) return {};

  size_t element_count = shape_[0] * shape_[1] * shape_[2];

  // The model's output logits are {batch_size*num_beams, input_seq_len, vocab_size}
  OrtValue* logits_of_last_token = output_raw_->GetOrtTensor();
  std::array<int64_t, 3> shape_last{shape_[0], 1, shape_[2]};
  if (shape_[1] != 1) {
    const size_t seq_length = shape_[1];
    const size_t vocab_size = shape_[2];
    const size_t num_beams = state_.params_->search.num_beams;

    // create new OrtValue for logits_of_last_token and use output_last_tokens_ to hold it
    output_last_tokens_ = OrtValue::CreateTensor(model_.p_device_logits_->GetAllocator(), shape_last, type_);

    if (type_ == Ort::TypeToTensorType<Ort::Float16_t> || type_ == Ort::TypeToTensorType<Ort::BFloat16_t>)
      logits_of_last_token_fp32_ = OrtValue::CreateTensor<float>(model_.p_device_logits_->GetAllocator(), shape_last);

    logits_of_last_token = output_last_tokens_.get();

    size_t element_size = Ort::SizeOf(type_);
    size_t vocab_index = 0;  // Simpler math to have this index go up by vocab_size for every logit chunk we process

    auto logits_raw = output_raw_->GetByteSpan();
    auto logits_last_tokens = ByteWrapTensor(*model_.p_device_logits_, *logits_of_last_token);

    for (int batch_index = 0; batch_index < state_.params_->search.batch_size; batch_index++) {
      // Find the first non pad token from the end
      size_t token_index = input_sequence_lengths[batch_index] - 1;
      for (int beam_index = 0; beam_index < num_beams; beam_index++) {
        auto target = logits_last_tokens.subspan(vocab_index * element_size, vocab_size * element_size);
        auto source = logits_raw.subspan((vocab_index * seq_length + token_index * vocab_size) * element_size, vocab_size * element_size);
        target.CopyFrom(source);
        vocab_index += vocab_size;
      }
    }

    element_count = shape_[0] * shape_[2];  // shape_[1] is now 1, so the element count must be updated
  }

  // Convert from float16/bfloat16 to float32 if necessary
  if (type_ == Ort::TypeToTensorType<Ort::Float16_t> || type_ == Ort::TypeToTensorType<Ort::BFloat16_t>) {
    Cast(*logits_of_last_token, logits_of_last_token_fp32_, *model_.p_device_logits_, Ort::TypeToTensorType<float>);
    logits_of_last_token = logits_of_last_token_fp32_.get();
  }

  if (logits_.empty() || logits_of_last_token->GetTensorMutableRawData() != logits_.Span().data())
    logits_ = WrapTensor<float>(*model_.p_device_logits_, *logits_of_last_token);

  return logits_;
}

void Logits::Update(const DeviceSpan<int32_t>& next_tokens, size_t new_kv_length) {
  if (selecting_compact_) {
    if (new_kv_length != 1) throw std::logic_error("compact selection requires single-token decode");
    state_.outputs_[output_index_] = compact_raw_->GetOrtTensor();
    return;
  }
  if (compact_raw_) state_.outputs_[output_index_] = output_raw_->GetOrtTensor();
  if (trimmed_prefill_logits_) {
    new_kv_length = 1;
  }

  if (output_raw_->ort_tensor_ && static_cast<size_t>(output_raw_->GetShape()[1]) == new_kv_length && new_kv_length == 1) {
    return;
  }

  // Store length of input sequence for each batch for the get step
  for (int b = 0; b < state_.params_->search.batch_size; b++) {
    // Find the first non pad token from the end
    size_t token_index = new_kv_length;
    while (token_index-- > 0) {
      auto next_token = const_cast<DeviceSpan<int32_t>&>(next_tokens).CpuSpan()[b * new_kv_length + token_index];
      if (next_token != model_.config_->model.pad_token_id)
        break;
    }
    input_sequence_lengths[b] = static_cast<int>(token_index + 1);
  }

  if (output_raw_->ort_tensor_ && static_cast<size_t>(output_raw_->GetShape()[1]) == new_kv_length) {
    return;
  }

  shape_[1] = new_kv_length;
  const int max_cap = state_.params_->max_graph_capture_length;
  const bool use_static = state_.params_->use_graph_capture && shape_[1] >= 1 && shape_[1] <= max_cap;
  const size_t static_cap_bytes = use_static ? static_cast<size_t>(shape_[0]) * max_cap * shape_[2] * Ort::SizeOf(type_) : 0;
  output_raw_->CreateTensor(shape_, use_static, static_cap_bytes);
  state_.outputs_[output_index_] = output_raw_->GetOrtTensor();
}

void Logits::Add() {
  output_index_ = state_.outputs_.size();

  state_.output_names_.push_back(model_.config_->model.decoder.outputs.logits.c_str());
  state_.outputs_.push_back(output_raw_->GetOrtTensor());
}

}  // namespace Generators
