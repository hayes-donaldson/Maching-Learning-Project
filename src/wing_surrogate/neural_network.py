from torch import nn


def build_model(input_size, output_size):
    return nn.Sequential(
        nn.Linear(input_size, 16), nn.Tanh(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, output_size),
    )