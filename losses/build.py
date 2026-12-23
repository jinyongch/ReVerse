from .bmn import BMNLoss


def build_loss(loss):
    if loss == "bmn":
        return BMNLoss()
    raise ValueError(f"Unsupported loss: {loss}. Only BMN loss is supported.")
