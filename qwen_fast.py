"""Optional Faster-Qwen adapter for staged FP32 Base narration.

Only the talker and code predictor use CUDA graphs. Keep the original CPU
prompt encoder and separate GPU decode pass to fit an 11 GiB Pascal card.
This adapter uses the pinned 0.5.4 generation API from requirements-qwen-fast.
"""
from __future__ import annotations

from qwen_staged import ContextExhausted, SpeechTokens

CONTEXT = 1024


def combine_codes(codes, reference, prefix: int) -> SpeechTokens:
    if reference is None or codes is None or not len(codes):
        raise ValueError("Faster-Qwen returned no reference or speech tokens")
    # fast_generate also returns when its static cache fills. A truncated
    # utterance must never become a reusable checkpoint.
    if prefix + len(codes) >= CONTEXT:
        raise ContextExhausted("Faster-Qwen context exhausted before end of speech")
    import torch

    combined = torch.cat([reference.to(codes.device), codes])
    return SpeechTokens(combined.cpu().numpy(), len(reference)).validate()


class GraphTalker:
    def __init__(self, engine):
        import torch
        from faster_qwen3_tts import FasterQwen3TTS
        from faster_qwen3_tts.predictor_graph import PredictorGraph
        from faster_qwen3_tts.talker_graph import TalkerGraph

        self.prompt = engine.reference_prompt
        self.full_text = engine.text_mode == "full"
        self.language = engine.language
        base = engine.model
        config = base.model.config.talker_config
        talker = base.model.talker
        predictor = talker.code_predictor
        opts = dict(device="cuda", dtype=torch.float32)
        code_graph = PredictorGraph(predictor, predictor.model.config, config.hidden_size,
                                    do_sample=True, top_k=50, temperature=.9, **opts)
        talker_graph = TalkerGraph(talker.model, config, max_seq_len=CONTEXT, **opts)
        self.fast = FasterQwen3TTS(base, code_graph, talker_graph, max_seq_len=CONTEXT, **opts)

    def tokens(self, text):
        import torch
        from faster_qwen3_tts.generate import fast_generate

        with torch.inference_mode():
            _, talker, cfg, embed, mask, tail, pad, ref = self.fast._prepare_generation(
                text=text, language=self.language, voice_clone_prompt=self.prompt,
                non_streaming_mode=self.full_text, append_silence=False)
            prefix = embed.shape[1]
            if prefix >= CONTEXT - 2:
                if self.full_text and ref is not None and len(ref) < CONTEXT - 2:
                    raise ContextExhausted("Faster-Qwen prompt exceeds available context")
                raise ValueError("Faster-Qwen reference exceeds available context. Use a shorter reference.")
            codes, _ = fast_generate(
                talker=talker, talker_input_embeds=embed, attention_mask=mask,
                trailing_text_hiddens=tail, tts_pad_embed=pad, config=cfg,
                predictor_graph=self.fast.predictor_graph, talker_graph=self.fast.talker_graph,
                max_new_tokens=CONTEXT - prefix, min_new_tokens=2,
                temperature=.9, top_k=50, top_p=1., do_sample=True, repetition_penalty=1.05)
            return combine_codes(codes, ref, prefix)
