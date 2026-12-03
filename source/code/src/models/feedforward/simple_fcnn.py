import torch

class SimpleFCNN(torch.nn.Module):
    def __init__(
            self, 
            channels=None,
            n_classes=10,
            activation=torch.nn.ReLU):
        super().__init__()
        widths = list(channels or [28 * 28])
        widths[0] = 28 * 28
        layers = []
        for input_width, output_width in zip(widths, widths[1:]):
            layers.extend((torch.nn.Linear(input_width, output_width), activation()))
        layers.append(torch.nn.Linear(widths[-1], n_classes))
        self.layers = torch.nn.Sequential(*layers)
        
        
    def __forward_kernel(self, signal):
        signal = signal.reshape([signal.shape[0], -1])
        '''if hasattr(self, 'placeholder'):
            signal = self.placeholder(signal) * 0'''
        ## YOUR CODE HERE
        # Pass the signal through the modules in forward
        signal = self.layers(signal)
        
        return signal

    def forward(self, batch):
        signal = batch['data']['image']
        signal = self.__forward_kernel(signal)
        
        # Put the result into the batch
        batch['signals'] = {'output': signal}
        
        # Perform postprocessing after we get the output
        self.postprocessing(batch)
        
        return batch
    
    def postprocessing(self, batch):
        
        # Take network's output from the batch
        signal = batch['signals']['output']
        
        ## YOUR CODE HERE
        signal = torch.argmax(signal, dim=1)
        '''if hasattr(self, 'placeholder'):
            signal = torch.zeros(
                signal.shape[0], dtype=torch.long, device=signal.device)
        '''
        # Put the processed result into the batch
        batch['postprocessed'] = {'class': signal}
