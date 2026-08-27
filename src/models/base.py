from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    do_sample: bool = False
    temperature: float = 0.0
    num_beams: int = 1

    def __post_init__(self) -> None:
        if self.do_sample or self.temperature != 0.0 or self.num_beams != 1:
            raise ValueError("Benchmark protocol requires greedy deterministic decoding")


@dataclass
class StepOutput:
    logits: Any
    frame_attention: Any | None = None
    cache: Any | None = None


class ModelAdapter(ABC):
    name: str
    checkpoint: str

    @abstractmethod
    def generate(self, video_frames: np.ndarray, prompt: str, generation_config: GenerationConfig) -> str:
        raise NotImplementedError

    def generate_batch(
        self,
        batch_video_frames: list[np.ndarray],
        prompts: list[str],
        generation_config: GenerationConfig,
    ) -> list[str]:
        if len(batch_video_frames) != len(prompts):
            raise ValueError("batch_video_frames and prompts must have the same length")
        return [
            self.generate(video_frames, prompt, generation_config)
            for video_frames, prompt in zip(batch_video_frames, prompts)
        ]

    def prepare_branch(self, video_frames: np.ndarray, prompt: str, branch: str, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{self.name} does not expose branch preparation")

    def decode_step(self, state: Any, token_ids: list[int], output_attentions: bool = False) -> StepOutput:
        raise NotImplementedError(f"{self.name} does not expose token-level forward")

    def forward_positive_feature(
        self,
        video_frames: np.ndarray,
        prompt: str,
        foreground_ref: dict[str, Any],
        alpha: float = 0.4,
        alpha_s: float = 0.4,
        beta: float = 0.4,
        use_evidence: bool = True,
    ) -> dict[str, Any]:
        """Forward pass with positive visual-feature enhancement via vision encoder hook.

        Args:
            video_frames: Input video frames as numpy array.
            prompt: Pre-formatted prompt string.
            foreground_ref: Dict with 'grid' (T, Ht, Wt) and 'fg' (Tensor[T, P]) foreground saliency.
            alpha: Weight for foreground saliency scaling.
            alpha_s: Weight for foreground persistence scaling.
            beta: Weight for directed motion evidence.
            use_evidence: If True, register the vision feature hook.

        Returns:
            Dict with 'logits' (Tensor) and 'delta' (float) relative feature change.
        """
        raise NotImplementedError(f"{self.name} does not support forward_positive_feature")

    def token_id_to_text(self, token_id: int) -> str:
        raise NotImplementedError

    @property
    def supports_step_logits(self) -> bool:
        return False

    @property
    def supports_frame_attention(self) -> bool:
        return False

    @property
    def supports_vision_layer_hooks(self) -> bool:
        return False
