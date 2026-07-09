# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import torch

import sglang_omni.models.qwen3_asr.request_builders as request_builders
from sglang_omni.models.qwen3_asr.audio_lengths import (
    qwen3_asr_audio_token_lengths,
    qwen3_asr_num_audio_tokens,
)
from sglang_omni.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASRProcessor
from sglang_omni.models.qwen3_asr.request_builders import (
    Qwen3ASRRequestData,
    make_qwen3_asr_scheduler_adapters,
)
from sglang_omni.proto import OmniRequest, StagePayload


class _FakeTokenizer:
    eos_token_id = 2
    vocab_size = 1000

    def __init__(self) -> None:
        self.encode_calls: list[str] = []
        self.decode_calls: list[dict] = []

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == "<|audio_pad|>"
        return 42

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        self.encode_calls.append(text)
        assert text == "<asr_text>"
        return [100, 101]

    def __call__(self, text: str, *, add_special_tokens: bool = False):
        assert not add_special_tokens
        audio_pad_count = text.count("<|audio_pad|>")
        return SimpleNamespace(input_ids=[11] + [42] * audio_pad_count + [12, 13, 14])

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        self.decode_calls.append(
            {
                "token_ids": list(token_ids),
                "skip_special_tokens": skip_special_tokens,
                "clean_up_tokenization_spaces": clean_up_tokenization_spaces,
            }
        )
        pieces = {
            10: "language English",
            100: "<asr_text>",
            101: "",
            20: " leading",
            21: "\u00a0middle",
            22: "  ",
            99: "<|endoftext|>",
        }
        text = "".join(pieces[token_id] for token_id in token_ids)
        if skip_special_tokens:
            text = text.replace("<|endoftext|>", "")
        return text


def test_qwen3_asr_audio_token_length_formula_is_shared() -> None:
    lengths = torch.tensor([0, 1, 99, 100, 101, 3000], dtype=torch.long)
    expected = torch.tensor([0, 1, 13, 13, 14, 390], dtype=torch.long)

    processor = object.__new__(Qwen3ASRProcessor)

    assert torch.equal(qwen3_asr_audio_token_lengths(lengths), expected)
    assert torch.equal(processor._get_feat_extract_output_lengths(lengths), expected)
    assert qwen3_asr_num_audio_tokens(3000) == 390


def test_qwen3_asr_request_builder_records_inclusive_audio_offsets(monkeypatch) -> None:
    num_mel_frames = 101
    num_audio_tokens = qwen3_asr_num_audio_tokens(num_mel_frames)
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, num_mel_frames), dtype=torch.long),
    )
    monkeypatch.setattr(
        request_builders,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=_FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    payload = StagePayload(
        request_id="req-asr",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = request_builder(payload)

    audio_item = data.req.multimodal_inputs.mm_items[0]
    start, end = audio_item.offsets[0]
    assert audio_item.feature_attention_mask.shape == (1, num_mel_frames)
    assert end - start + 1 == num_audio_tokens
    assert data.prompt_token_ids[start : end + 1] == (
        [audio_item.pad_value] * num_audio_tokens
    )


def test_qwen3_asr_cached_resampler_matches_functional() -> None:
    # PR-A/A1: the cached transforms.Resample must be numerically equivalent to
    # functional.resample (same sinc kernel), so corpus_wer cannot move.
    import torchaudio

    torch.manual_seed(0)
    wav = torch.randn(24000)
    cached = request_builders._get_resampler(24000, request_builders._SAMPLE_RATE)(wav)
    reference = torchaudio.functional.resample(
        wav, 24000, request_builders._SAMPLE_RATE
    )
    assert cached.shape == reference.shape
    assert torch.allclose(cached, reference, atol=1e-5)


def test_qwen3_asr_decode_mono_f32_soundfile_wav() -> None:
    # PR-A: soundfile WAV decode must reproduce the source PCM exactly (the
    # microbenchmark measured max_abs_diff==0 vs torchaudio), so corpus_wer holds.
    import io as _io

    import soundfile as sf

    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(2400).astype(np.float32) * 0.1)
    buf = _io.BytesIO()
    sf.write(buf, wav, 24000, format="WAV", subtype="FLOAT")
    audio, sr = request_builders._decode_mono_f32(buf.getvalue())
    assert sr == 24000
    assert audio.dtype == torch.float32 and audio.ndim == 1
    assert torch.allclose(audio, torch.from_numpy(wav), atol=1e-6)


def test_qwen3_asr_fingerprint_raw_input_stable() -> None:
    # PR-A/A2: hash the raw input (bytes/path) instead of the decoded buffer.
    audio = np.zeros(1600, dtype=np.float32)
    fp_bytes = request_builders._audio_fingerprint_for(b"wavbytes", audio)
    # Same raw input -> same key regardless of the decoded buffer contents.
    assert fp_bytes == request_builders._audio_fingerprint_for(
        b"wavbytes", np.ones(10, dtype=np.float32)
    )
    assert fp_bytes == hashlib.blake2b(b"wavbytes", digest_size=16).hexdigest()
    # Different audio -> different key.
    assert request_builders._audio_fingerprint_for(b"other", audio) != fp_bytes
    # Path/url string is hashed by value.
    assert (
        request_builders._audio_fingerprint_for("/tmp/a.wav", audio)
        == hashlib.blake2b("/tmp/a.wav".encode("utf-8"), digest_size=16).hexdigest()
    )
    # Unknown input type falls back to hashing the decoded buffer (stable key).
    assert request_builders._audio_fingerprint_for(
        object(), audio
    ) == request_builders._audio_fingerprint(audio)


def test_qwen3_asr_result_adapter_decodes_without_text_round_trip() -> None:
    tokenizer = _FakeTokenizer()
    _, result_adapter = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-asr",
        request=OmniRequest(inputs={}),
        data={},
    )
    data = Qwen3ASRRequestData(
        output_ids=[10, 100, 101, 20, 21, 22, 99],
        stage_payload=payload,
        language="en",
        audio_duration_s=1.25,
    )

    result = result_adapter(data)

    assert result.data["text"] == " leading\u00a0middle  "
    assert tokenizer.encode_calls == ["<asr_text>"]
    assert tokenizer.decode_calls[-1] == {
        "token_ids": [20, 21, 22, 99],
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }
