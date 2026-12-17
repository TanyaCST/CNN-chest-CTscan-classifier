import numpy as np
from pathlib import Path
from PIL import Image

# ==================================================================================
# Discretization: Extracting x and y for train, test, and valid
# ==================================================================================
INPUT_PATHS = ["all_data/train", "all_data/test", "all_data/valid"]
IMAGE_EXTS = {".png"}

def discretize_x(input_path):
    """ Converts 
    """
    x = np.array([])
    paths = Path(input_path).glob("*.png")
    scale = 255.0

    for p in paths:
        x = np.stack([np.asarray(Image.open(p))/scale], axis=0)

    return x

def label_y(input_path):
    """
    """
    root = Path(input_path).resolve()
    output_label = np.array([])

    if not root.is_dir():
        summary.append(f"{input_path}: MISSING ({root})")
        continue

    all_files = [p for p in root.rglob("*") if p.is_file() and output_dir not in p.parents]
    images = sorted(p for p in all_files if p.suffix.lower() in IMAGE_EXTS)

    for idx, img_path in enumerate(images, start=1):
        print(idx, img_path)

# Assigning discretized x
# x_train = discretize_x(INPUT_PATHS[0])
# x_test = discretize_x(INPUT_PATHS[1])
# x_valid = discretize_x(INPUT_PATHS[2])

y_train = label_y(INPUT_PATHS[0])
# y_test = label_y(INPUT_PATHS[1])
# y_valid = label_y(INPUT_PATHS[2])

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