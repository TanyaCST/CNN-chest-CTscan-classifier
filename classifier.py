import numpy as np
from pathlib import Path
from PIL import Image

# ==================================================================================
# Discretization: Extracting x and y for train, test, and valid
# ==================================================================================
INPUT_PATHS = ["Data/train", "Data/test", "Data/valid"]


def discretize_x(input_path):
    x = np.array()
    paths = Path(input_path).glob("*.png")
    scale = 255.0

    for p in paths:
        x = np.stack([np.asarray(Image.open(p))/scale], axis=0)

    return x

def label_y(input_path):
    pass

# ==================================================================================
# CNN Construction
# ==================================================================================

# Define Net class
class Net(nn.Module):
    def __init__(self, num_layers):
        super(Net, self).__init__()
        self.layers = self.set_layers(num_layers)
        self.activation = torch.nn.Tanh()

    def set_layers(self, num_layers):
        """ Returns a list of layers with width 10.
            The number of layers is defined by parameter
        """
        layers = nn.ModuleList()
        for i in range(num_layers):
          # If there is no existing layers, 1-> 10
          if len(layers) == 0:
            layers.append(torch.nn.Linear(1,10))

          # If reaching the end of layers, prepare for output: 10->1
          elif i+1 == num_layers:
            layers.append(torch.nn.Linear(10,1))

          else:
            layers.append((torch.nn.Linear(10,10)))

        return layers

    def forward(self, x):
        for i in range(len(self.layers)):
          if i+1 == len(self.layers):
            x = self.layers[i](x)
          else:
            x = self.layers[i](x)
            x = self.activation(x)
        return x

# ==================================================================================
# Testing
# ==================================================================================

# ==================================================================================
# Validation
# ==================================================================================