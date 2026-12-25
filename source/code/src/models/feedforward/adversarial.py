import torch
import copy


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, strength):
        ctx.strength = strength
        return signal.view_as(signal)

    @staticmethod
    def backward(ctx, grad_output):
        ### YOUR CODE HERE
        return -ctx.strength * grad_output, None


class GradientReversalLayer(torch.nn.Module):
    def __init__(self, strength=1.0):
        super().__init__()
        self.strength = float(strength)

    def forward(self, signal):
        return GradientReversalFunction.apply(signal, self.strength)


class GAN(torch.nn.Module):
    def __init__(
            self,
            channels,
            gradient_reversal_strength=1.0,
            activation=lambda: torch.nn.LeakyReLU(negative_slope=0.5)
        ):
        ...
        ## YOUR CODE HERE
        super().__init__()
        self.generator_discriminator_bridge = (
            GradientReversalLayer(gradient_reversal_strength))
        self.gradient_reversal = self.generator_discriminator_bridge
        self.generator = torch.nn.Sequential(
            torch.nn.Linear(channels[0], channels[1]),
            activation(),
            torch.nn.Linear(channels[1], channels[2]),
            torch.nn.Tanh()
        )

        self.discriminator = torch.nn.Sequential(
            torch.nn.Linear(channels[2], channels[1]),
            activation(),
            torch.nn.Linear(channels[1], channels[0])
        )

        self.classifier = torch.nn.Linear(channels[0], 1)

    '''def discriminate(self, signal):
        signal = signal.reshape(signal.shape[0], -1)
        features = self.discriminator(signal)
        return self.classifier(features).flatten()'''

    def forward(self, batch):
        noise = batch['data']['noise']
        generated = self.generator(noise)
        reversed_generated = self.generator_discriminator_bridge(generated)
        real = batch['data'].get('real')
        if real is None:
            real = batch['data'].get('image')

        if real is not None:
            real_flat = real.reshape(real.shape[0], -1)
            combined = torch.cat([reversed_generated, real_flat], dim=0)
            scores = self.classifier(self.discriminator(combined)).flatten()
            batch_size = reversed_generated.shape[0]
            fake_scores = scores[:batch_size]
            real_scores = scores[batch_size:]
            discriminator_scores = scores
        else:
            fake_scores = self.classifier(
                self.discriminator(reversed_generated)
            ).flatten()
            real_scores = torch.empty(0, device=fake_scores.device)
            discriminator_scores = fake_scores

        batch['signals'] = {
            'generated': generated,
            'discriminator_scores': discriminator_scores,
            'fake_scores': fake_scores,
            'real_scores': real_scores,
            'discriminator_logits': discriminator_scores,
            'fake_logits': fake_scores,
            'real_logits': real_scores,
        }

        batch['postprocessed'] = {
            'discriminator_score': discriminator_scores,
            'fake_score': fake_scores,
            'real_score': real_scores,
            'discriminator_probability': torch.sigmoid(
                discriminator_scores
            ),
            'fake_probability': torch.sigmoid(fake_scores),
            'real_probability': torch.sigmoid(real_scores),
        }

        return batch