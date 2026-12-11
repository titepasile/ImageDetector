"""Native-patch indexing shared by the detector and spectral pretraining."""


def local_patch_indices(batch):
    """Use host-prepared indices when available; direct model calls still work.

    Boolean CUDA indexing discovers its output size on the host, synchronizing
    the stream. These flat, row-major indices describe exactly the same patches.
    A moved batch's local_mask and local_indices must be kept consistent.
    """
    indices = batch.get("local_indices")
    if indices is None:
        indices = batch["local_mask"].flatten().nonzero().flatten()
    return indices
