from torch import nn


def build_model(input_size, output_size):
    return nn.Sequential(
        nn.Linear(input_size, 64), nn.Tanh(),
        nn.Linear(64, 32), nn.Tanh(),
        nn.Linear(32, output_size),
    )