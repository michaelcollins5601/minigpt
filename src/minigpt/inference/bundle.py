"""Metadata preflight. Weight loading and numeric parity checks belong to M4."""

from hashlib import sha256
from math import prod

from minigpt.contracts.bundle import InferenceBundle
from minigpt.contracts.identity import CompatibilityError, canonical_bytes
from minigpt.models.config import ModelConfig

from .config import RuntimeProfile


def check_bundle(bundle: InferenceBundle, model: ModelConfig, runtime: RuntimeProfile) -> None:
    for ref, record in ((bundle.config, model), (bundle.runtime, runtime)):
        raw = canonical_bytes(record)
        if sha256(raw).hexdigest() != ref.sha256 or len(raw) != ref.size_bytes:
            raise CompatibilityError(f"Expected canonical {ref.kind} bytes")
    if (
        bundle.architecture_id != model.architecture_id
        or bundle.candidate_id != model.candidate_id
        or bundle.loader_id != "tiny-loader-v1"
        or bundle.unique_parameters != sum(prod(s) for s in model.weight_shapes().values())
        or runtime.context_length != model.context_length
    ):
        raise CompatibilityError("Incompatible model or runtime metadata")
    if (
        bundle.tokenizer.sha256 != model.tokenizer_sha256
        or bundle.template.sha256 != model.template_sha256
    ):
        raise CompatibilityError("Incompatible tokenizer or template")
    reference = bundle.reference
    if (
        len(reference.input_ids) > model.context_length
        or max(reference.input_ids) >= model.vocab_size
        or len(reference.next_logits) != model.vocab_size
        or reference.greedy_id >= model.vocab_size
    ):
        raise CompatibilityError("Invalid reference dimensions or token ID")
