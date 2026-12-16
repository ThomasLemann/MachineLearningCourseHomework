import torch

class Autoencoder(torch.nn.Module):
    def __init__(
            self,
            channels,
            activation=torch.nn.ReLU):
        ...
        super().__init__()
        ## YOUR CODE HERE
        if not hasattr(self, 'encoder'):
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(channels[0], channels[1]),
                activation(),
                torch.nn.Linear(channels[1], channels[2])
            )
        if not hasattr(self, 'decoder'):
            self.decoder = torch.nn.Sequential(
                torch.nn.Linear(channels[2], channels[1]),
                activation(),
                torch.nn.Linear(channels[1], channels[0])
            )

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        res = signal.reshape(signal.shape[0], -1)
        res = self.encoder(res)
        res = self.decoder(res)
        ## YOUR CODE HERE
        res = res.reshape(input_shape)
        return res

    def forward(self, batch):
        ## YOUR CODE HERE
        if 'signals' not in batch:
            batch['signals'] = {}

        batch['signals']['reconstruction'] = (
            self.__forward_kernel(batch['data']['image'])
        )
        return batch
