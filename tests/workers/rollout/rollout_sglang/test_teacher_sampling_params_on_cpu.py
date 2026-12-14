# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Teacher requests must satisfy SGLang's real sampling schema."""

from types import SimpleNamespace

import pytest
from sglang.srt.sampling.sampling_params import SamplingParams

from verl.workers.rollout.sglang_rollout import async_sglang_server as server


@pytest.mark.asyncio
@pytest.mark.parametrize("detokenize", [False, True, None])
@pytest.mark.parametrize("topk", [0, 2])
async def test_teacher_sampling_params_keep_logprobs(monkeypatch, detokenize, topk):
    captured = []

    async def generate_request(request, _context):
        # The real SGLang schema rejects detokenize before the fix. Keep this
        # validation real while avoiding model loading and GPU execution.
        SamplingParams(**request.sampling_params)
        captured.append(request)
        yield {
            "output_ids": [7],
            "meta_info": {
                "finish_reason": {"type": "length"},
                "output_token_logprobs": [(-0.5, 7, None)],
                "input_token_logprobs": [(None, 1, None), (-0.2, 2, None)],
                "input_top_logprobs": [[], [(-0.2, 2, None), (-1.2, 3, None)]],
            },
        }

    instance = SimpleNamespace(
        _disaggregation_role=None,
        config=SimpleNamespace(
            max_model_len=64,
            response_length=8,
            prompt_length=8,
            enable_rollout_routing_replay=False,
            external_kv_cache_invalidation=None,
            mtp=None,
        ),
        lora_as_adapter=False,
        global_steps=0,
        tokenizer_manager=SimpleNamespace(generate_request=generate_request),
    )
    monkeypatch.setattr(
        server.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "teacher-test")
    )
    params = {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": topk}
    if detokenize is not None:
        params["detokenize"] = detokenize

    result = await server.SGLangHttpServer.generate(instance, [1, 2], params, "teacher-test")

    request = captured[0]
    assert "detokenize" not in request.sampling_params
    assert request.sampling_params["temperature"] == 1.0
    assert request.sampling_params["max_new_tokens"] == 1
    assert request.return_logprob is True
    assert request.logprob_start_len == 0
    if topk:
        assert request.top_logprobs_num == topk
        assert result.extra_fields["prompt_ids"][0] == [2, 3]
    else:
        assert result.extra_fields["prompt_ids"][0] == [2]
    assert result.token_ids == [7]
    assert result.log_probs == [-0.5]
    assert len(result.extra_fields["prompt_logprobs"]) == 2
