def build_dataset(name, **kwargs):
    if name != "REVERSE":
        raise ValueError(f"Unsupported dataset: {name}. Only REVERSE is supported.")

    from .reverse import REVERSE

    return REVERSE(dataset=name, **kwargs)
