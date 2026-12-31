def initialize_model(model):
    return model


def maybe_offload_embeddings(model: nn.Module, prefix: str) -> None:
    """Offload the input embeddings `cpu_offload_params` selects through UVA.

    Models build their embeddings directly.
    """
