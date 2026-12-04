import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm # print progress bar 
import matplotlib.pyplot as plt # plot
import numpy as np
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")
import sys
import random
import os
import argparse
import wandb

# Reproducibility configuration
random.seed(113)
np.random.seed(113)
torch.manual_seed(113)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(113) 
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def parse_args():
    parser = argparse.ArgumentParser(description='CNN LTT training for BiSSE')
    parser.add_argument('--wandb-project', default='bisse-cnn-ltt', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name (auto-generated if None)')
    parser.add_argument('--checkpoint-dir', default='checkpoints/CNN_ltt', help='Directory to save checkpoints')
    parser.add_argument('--data-dir', default='creation_bisse/big', help='Directory containing LTT encodings and parameters')
    parser.add_argument('--prediction-dir', default='prediction/CNN_ltt', help='Directory to save predictions and split indices')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', '--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--lr-scheduler', action='store_true', help='Use LR scheduler')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='Factor to reduce LR')
    parser.add_argument('--lr-patience', type=int, default=3, help='Patience for LR scheduler')
    parser.add_argument('--n-hidden', type=int, default=16, help='Number of hidden channels in first conv layer')
    parser.add_argument('--n-layers', type=int, default=3, help='Number of conv layers')
    parser.add_argument('--kernel-size', type=int, default=5, help='Kernel size for conv layers')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout probability')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='Weight decay for optimizer')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'adamw', 'sgd'], help='Optimizer type')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu, auto-detect if None)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate, do not train')
    parser.add_argument('--loss-type', default='mae', choices=['mae', 'weighted'], help='Type of loss function')
    parser.add_argument('--loss-weights', nargs=4, type=float, default=None, 
                        help='Weights for each parameter in weighted loss [turnover, lambda1, lambda2, q01]. If None, uses intelligent defaults based on parameter ranges')
    return parser.parse_args()

args = parse_args()

# Define intelligent default weights based on RESCALED parameter ranges
# These weights normalize the loss by dividing by each parameter's range
# This ensures that a 10% error has the same weight regardless of parameter scale
parameter_ranges = {
    'turnover': 1.0,     # range [0.0, 1.0] = 1.0
    'lambda1': 0.99,     # range [0.01, 1.0] = 0.99 (approximation after rescaling)
    'lambda2': 0.999,    # range [0.001, 1.0] = 0.999 (approximation after rescaling)
    'q01': 0.0999        # range approximate after rescaling by norm_factor
}

default_loss_weights = [
    1.0 / parameter_ranges['turnover'],
    1.0 / parameter_ranges['lambda1'],
    1.0 / parameter_ranges['lambda2'],
    1.0 / parameter_ranges['q01']
]

# Use default weights if none provided
if args.loss_weights is None:
    args.loss_weights = default_loss_weights
    print(f"Using intelligent default loss weights for RESCALED parameters: {args.loss_weights}")
    print("Normalization: weight = 1/rescaled_parameter_range to equalize relative errors")
    print("CNN_ltt rescaled ranges: turnover≈1.0, lambda1_rescaled≈3.0, lambda2_rescaled≈3.0, q01_rescaled≈0.3")
    print("Note: lambda1, lambda2, q01 are rescaled by norm_factor during preprocessing")
else:
    print(f"Using user-specified loss weights: {args.loss_weights}")
    print("Warning: Make sure your weights are appropriate for RESCALED parameters [turnover, lambda1_rescaled, lambda2_rescaled, q01_rescaled]")

# Device configuration
if args.device is None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device(args.device)

print(f"Using device: {device}")

os.makedirs(args.checkpoint_dir, exist_ok=True)
os.makedirs(args.prediction_dir, exist_ok=True)

# Wandb configuration
config = {
    'batch_size': args.batch_size,
    'learning_rate': args.lr,
    'epochs': args.epochs,
    'patience': args.patience,
    'n_hidden': args.n_hidden,
    'n_layers': args.n_layers,
    'kernel_size': args.kernel_size,
    'dropout': args.dropout,
    'weight_decay': args.weight_decay,
    'optimizer': args.optimizer,
    'device': str(device),
    'model': 'CNN_LTT',
    'dataset': 'bisse_ltt',
    'loss_type': args.loss_type,
    'loss_weights': args.loss_weights,
    'lr_factor': args.lr_factor,
    'lr_patience': args.lr_patience,
    'lr_scheduler': 'ReduceLROnPlateau',
}

wandb.init(
    project=args.wandb_project,
    name=args.wandb_run_name,
    config=config,
    mode="offline"
)

print("Chargement des données LTT")

# Load LTT data from all files
encoding_path = os.path.join(args.data_dir, "ltt")
file_names = [
    "ltt_encoding_rescale1.csv",
    "ltt_encoding_rescale2.csv",
    "ltt_encoding_rescale3.csv",
    "ltt_encoding_rescale4.csv",
    "ltt_encoding_rescale5.csv",
    "ltt_encoding_rescale6.csv",
    "ltt_encoding_rescale7.csv",
    "ltt_encoding_rescale8.csv",
    "ltt_encoding_rescale9.csv",
    "ltt_encoding_rescale10.csv",
    "ltt_encoding_rescale11.csv"
]
file_paths = [os.path.join(encoding_path, file_name) for file_name in file_names]

# Define column names for BiSSE parameters
column_names = ['index', 'lambda1', 'lambda2', 'turnover', 'sampling_frac', 'tree_size', 'mu1', 'mu2', 'net_rate1', 'net_rate2', 'q01', 'q10', 'lambda2_ratio', 'q01_ratio']

# Function for renaming columns
def rename_columns(df, names):
    df = df.rename(columns={i: names[i] for i in range(len(names))})
    return df

# Load the LTT files and their associated rescaling factors
print("Loading LTT files and rescaling factors to get exactly 100,000 samples...")
ltt_df_list = []
param_df_list = []
total_samples = 0
target_samples = 100000
param_base_path = args.data_dir

for file_idx, file_path in enumerate(file_paths, start=1):
    print(f"Loading file {file_idx}/11: {file_path}")
    df_temp = pd.read_csv(file_path)
    df_temp.fillna(0, inplace=True)
    df_temp = pd.DataFrame(np.transpose(df_temp))
    df_temp = df_temp.iloc[1:]

    param_file_path = os.path.join(param_base_path, f"output_params{file_idx}.txt")
    param_df_temp = pd.read_csv(param_file_path, sep='\t', header=None, index_col=0)
    param_df_temp = rename_columns(param_df_temp, column_names)

    rescale_file = os.path.join(encoding_path, f"rescale_factors_{file_idx}.csv")
    rescale_factors_df = pd.read_csv(rescale_file)
    rescale_factors_i = rescale_factors_df.iloc[:, 0].values

    min_len = min(len(df_temp), len(param_df_temp), len(rescale_factors_i))
    df_temp = df_temp.iloc[:min_len].reset_index(drop=True)
    param_df_temp = param_df_temp.iloc[:min_len].reset_index(drop=True)
    rescale_factors_i = rescale_factors_i[:min_len]

    remaining_samples = target_samples - total_samples
    samples_to_take = min(min_len, remaining_samples)
    if samples_to_take <= 0:
        break

    df_temp = df_temp.iloc[:samples_to_take].reset_index(drop=True)
    param_df_temp = param_df_temp.iloc[:samples_to_take].reset_index(drop=True)
    rescale_factors_i = rescale_factors_i[:samples_to_take]

    ltt_df_list.append(df_temp)

    param_df_temp['norm_factor'] = rescale_factors_i
    param_df_temp['lambda1_rescaled'] = param_df_temp['lambda1'] * param_df_temp['norm_factor']
    param_df_temp['lambda2_rescaled'] = param_df_temp['lambda2'] * param_df_temp['norm_factor']
    param_df_temp['q01_rescaled'] = param_df_temp['q01'] * param_df_temp['norm_factor']
    param_df_list.append(param_df_temp)

    total_samples += samples_to_take
    print(f"  Shape LTT: {df_temp.shape}, Params: {param_df_temp.shape}, samples taken: {samples_to_take}")

    if total_samples >= target_samples:
        print(f"Reached target of {target_samples} samples after file {file_idx}")
        break

# Concatenate all DataFrames
ltt_df = pd.concat(ltt_df_list, ignore_index=True)
param_df = pd.concat(param_df_list, ignore_index=True)
print(f"Final combined shape: {ltt_df.shape}")
print(f"Final parameter shape: {param_df.shape}")
print(f"Total samples: {len(ltt_df)}")

# Check for missing values
if ltt_df.isnull().sum().sum() > 0:
    print("Warning: Found NaN values in the data")
    print("NaN count per column:")
    print(ltt_df.isnull().sum()[ltt_df.isnull().sum() > 0])

print("First few rows of the LTT data:")
print(ltt_df.head())
print(f"Shape of LTT dataframe: {ltt_df.shape}")
print("First few parameter values:")
print(param_df[['turnover', 'lambda1', 'lambda2', 'q01', 'norm_factor']].head())

n_trees = len(ltt_df)

# Division of the dataset into training, validation and test sets
n_train = int(0.9 * n_trees)
n_valid = int(0.05 * n_trees)
n_test = n_trees - n_train - n_valid

print(f"Total number of trees in train: {n_train}")
# Split trees into training, validation, and test sets.
ind = np.arange(0, n_trees) 
np.random.shuffle(ind) 

train_ind = ind[0:n_train]  
valid_ind = ind[n_train:n_train + n_valid]  
test_ind  = ind[n_train + n_valid:] 

np.save(os.path.join(args.prediction_dir, "test_indices_bisse_cnn_ltt.npy"), test_ind)
np.save(os.path.join(args.prediction_dir, "train_indices_bisse_cnn_ltt.npy"), train_ind)
np.save(os.path.join(args.prediction_dir, "valid_indices_bisse_cnn_ltt.npy"), valid_ind)

print(f"Training set: {n_train} trees")
print(f"Validation set: {n_valid} trees")
print(f"Test set: {n_test} trees")

# Select inputs using iloc (preserves ordering given by indices)
train_inputs = ltt_df.iloc[train_ind]
valid_inputs = ltt_df.iloc[valid_ind]
test_inputs = ltt_df.iloc[test_ind]

# Parameters to predict
target_1 = "turnover"
target_2 = "lambda1_rescaled"
target_3 = "lambda2_rescaled"
target_4 = "q01_rescaled"

targets_df = param_df[[target_1, target_2, target_3, target_4]]
true = torch.tensor(targets_df.values).float()

print("First few parameter values (RESCALED for training):")
print(targets_df.head())

print(f"Shape of parameter tensor: {true.shape}")
print(f"Target parameters: {target_1}, {target_2}, {target_3}, {target_4}")

train_targets = true[train_ind].to(device)
valid_targets = true[valid_ind].to(device)
test_targets = true[test_ind].to(device)

batch_size_max = args.batch_size

train_inputs_tensor = torch.tensor(ltt_df.iloc[train_ind].values).float().to(device)
valid_inputs_tensor = torch.tensor(ltt_df.iloc[valid_ind].values).float().to(device)
test_inputs_tensor = torch.tensor(ltt_df.iloc[test_ind].values).float().to(device)

# Create PyTorch datasets
train_dataset = TensorDataset(train_inputs_tensor, train_targets)
valid_dataset = TensorDataset(valid_inputs_tensor, valid_targets)
test_dataset = TensorDataset(test_inputs_tensor, test_targets)

# Create data loaders
train_dl = DataLoader(train_dataset, batch_size=batch_size_max, shuffle=True)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size_max, shuffle=False)
test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Build the neural network
n_input = train_inputs_tensor.shape[1]
print(f"Number of input features: {n_input}")
n_out = 4  # 4 target parameters
n_hidden = args.n_hidden  # number of neurons in the hidden layers
p_dropout = args.dropout  # dropout probability
n_epochs = args.epochs  # maximum number of epochs for the training
patience = args.patience  # patience of the early stopping
n_layer = args.n_layers
ker_size = args.kernel_size

# Define custom weighted loss function
class WeightedL1Loss(nn.Module):
    """
    Weighted L1 Loss that normalizes errors by parameter ranges.
    
    The loss is computed as: mean(|pred - true| * weights)
    where weights = 1/range for each parameter.
    
    This ensures that a 10% relative error has the same impact 
    regardless of the parameter's absolute scale.
    """
    def __init__(self, weights):
        super(WeightedL1Loss, self).__init__()
        self.weights = torch.tensor(weights, dtype=torch.float32)
        
    def forward(self, outputs, targets):
        # Move weights to the same device as outputs
        weights = self.weights.to(outputs.device)
        # Compute L1 loss for each parameter
        l1_losses = torch.abs(outputs - targets)
        # Apply weights (1/range) to normalize by parameter scale
        weighted_losses = l1_losses * weights.unsqueeze(0)
        # Return mean of weighted losses
        return torch.mean(weighted_losses)

class CNN(nn.Module):
    def __init__(self, n_input, n_out, n_hidden, n_layer, ker_size, p_dropout):
        super(CNN, self).__init__()
        self.n_layer = n_layer
        self.dropout = nn.Dropout(p=p_dropout)
        
        self.conv_layers = nn.ModuleList()
        
        self.conv_layers.append(
            nn.Conv1d(in_channels=1, out_channels=n_hidden, kernel_size=ker_size)
        )
        
        for i in range(1, n_layer):
            in_channels = n_hidden * (2 ** (i-1))
            out_channels = n_hidden * (2 ** i)
            self.conv_layers.append(
                nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=ker_size)
            )
        
        n_flatten = self.compute_dim_output_flatten_cnn(n_input, n_layer, ker_size)
        
        # Number of output channels in the final convolutional layer
        final_channels = n_hidden * (2 ** (n_layer - 1))
        
        # Couches fully connected
        self.fc1 = nn.Linear(in_features=n_flatten * final_channels, out_features=100)
        self.fc2 = nn.Linear(in_features=100, out_features=n_out)

    def forward(self, x):
        for i, conv_layer in enumerate(self.conv_layers):
            x = F.relu(conv_layer(x))
            x = self.dropout(x)
            x = F.avg_pool1d(x, kernel_size=2)

        x = torch.flatten(x, start_dim=1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  
        x = self.fc2(x)
        return x

    def compute_dim_output_flatten_cnn(self, n_input, n_layer, ker_size):
        for i in range(n_layer):
            n_input = (n_input - ker_size + 1) // 2
        return n_input 

cnn = CNN(n_input, n_out, n_hidden, n_layer, ker_size, p_dropout).to(device)
num_params = sum(p.numel() for p in cnn.parameters() if p.requires_grad)
print(f"Number of parameters in the model: {num_params}")
print(f"Model architecture: {n_layer} conv layers, {n_hidden} hidden channels, kernel size {ker_size}")

# Log model info to wandb
wandb.log({"model_parameters": num_params})

# Optimizer configuration
learning_rate = config['learning_rate']
weight_decay = config['weight_decay']
optimizer_type = config['optimizer']
betas = (0.9, 0.999)
eps = 1e-08
amsgrad = False

# Create optimizer based on type
if optimizer_type == 'adam':
    opt = torch.optim.Adam(cnn.parameters(), lr=learning_rate, betas=betas, eps=eps, 
                          weight_decay=weight_decay, amsgrad=amsgrad)
else:
    raise ValueError(f"Unsupported optimizer: {optimizer_type}")

print(f"Using optimizer: {optimizer_type}")
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=args.lr_factor, patience=args.lr_patience, verbose=True)

# Loss function configuration
if config['loss_type'] == 'mae':
    loss_fn = nn.L1Loss()
    print("Using L1 (MAE) loss function")
elif config['loss_type'] == 'weighted':
    loss_fn = WeightedL1Loss(config['loss_weights'])
    print(f"Using Weighted L1 loss function with weights: {config['loss_weights']}")
else:
    raise ValueError(f"Unsupported loss type: {config['loss_type']}")


num_params = sum(p.numel() for p in cnn.parameters() if p.requires_grad)
print(f"Number of parameters in the model: {num_params}")
# Log model info to wandb
wandb.log({"model_parameters": num_params})


# Checkpoint handling
start_epoch = 1
best_val_loss = float('inf')
job_name = os.environ.get("SLURM_JOB_NAME", "default_run")
checkpoint_path = os.path.join(
    args.checkpoint_dir,
    f"{job_name}_best.pth"
)

if args.resume and os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cnn.load_state_dict(checkpoint['model_state_dict'])
    opt.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    print(f"Resuming from epoch {start_epoch}, best val loss: {best_val_loss:.6f}")

# Evaluation only mode
if args.eval_only:
    if os.path.exists(checkpoint_path):
        print(f"Loading model for evaluation from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        cnn.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint.get('val_loss', 'N/A')}")
    else:
        print("❌ No checkpoint found for evaluation!")
        sys.exit(1)
        
    # Evaluation sur le test set
    cnn.eval()
    pred = [[] for _ in range(n_out)]
    true_list = [[] for _ in range(n_out)] 

    with torch.no_grad():
        for inputs, targets in tqdm(test_dl, desc="Test evaluation"):
            inputs, targets = inputs.to(device), targets.to(device)
            output = cnn(inputs.unsqueeze(1))
            p = output.cpu().numpy()
            t = targets.cpu().numpy()
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_list[i].extend(t[:, i])

    # Calculate the metrics
    target_names = ["turnover", "lambda1", "lambda2", "q01"]
    pred_np = np.array(pred)
    true_vals = np.array(true_list)

    # De-rescale lambda1/lambda2/q01 predictions and targets for evaluation on the original scale
    test_norm_factors = param_df.iloc[test_ind]['norm_factor'].values
    pred_unscaled = np.zeros_like(pred_np)
    true_unscaled = np.zeros_like(true_vals)

    pred_unscaled[0] = pred_np[0]
    true_unscaled[0] = true_vals[0]
    pred_unscaled[1] = pred_np[1] / test_norm_factors
    pred_unscaled[2] = pred_np[2] / test_norm_factors
    pred_unscaled[3] = pred_np[3] / test_norm_factors
    true_unscaled[1] = true_vals[1] / test_norm_factors
    true_unscaled[2] = true_vals[2] / test_norm_factors
    true_unscaled[3] = true_vals[3] / test_norm_factors

    pred_np = pred_unscaled
    true_vals = true_unscaled
    pred = [pred_np[i] for i in range(n_out)]
    true_list = [true_vals[i] for i in range(n_out)]
    
    print("\n" + "="*60)
    print("                ÉVALUATION CNN_LTT")
    print("="*60)    
    # Save the results in the test directory of the CNN_LTT dataset
    pred_dir = os.path.join(args.prediction_dir, "test")
    os.makedirs(pred_dir, exist_ok=True)

    file_path = os.path.join(pred_dir, f"pred_bisse_CNN_ltt_test_{job_name}.npy")
    true_path = os.path.join(pred_dir, "true_CNN_ltt_test.npy")
    np.save(file_path, pred_np)
    np.save(true_path, true_vals)
    
    print(f"Predictions saved: {os.path.basename(file_path)}")
    print(f"Reference values saved: {os.path.basename(true_path)}")
    wandb.finish()
    sys.exit(0)

# Training functions
def train_batch(inputs, targets):
    opt.zero_grad()
    outputs = cnn(inputs)
    loss = loss_fn(outputs, targets)
    loss.backward()
    opt.step()
    return loss.item()

def valid_batch(inputs, targets):
    outputs = cnn(inputs)
    loss = loss_fn(outputs, targets)
    return loss.item()

# Main training loop
epoch = start_epoch
trigger = 0
last_loss = best_val_loss
train_losses = []
valid_losses = []

print(f"Starting training from epoch {epoch}")

while epoch < n_epochs and trigger < patience:
    cnn.train()
    train_loss = []
    for inputs, targets in tqdm(train_dl, desc=f"Epoch {epoch} - Train"):
        inputs, targets = inputs.to(device), targets.to(device)
        loss = train_batch(inputs.unsqueeze(1), targets)
        train_loss.append(loss)
        
    epoch_train_loss = np.mean(train_loss)
    print(f"epoch {epoch}/{n_epochs} - train - loss: {epoch_train_loss}")
    train_losses.append(epoch_train_loss)

    cnn.eval()
    valid_loss = []
    with torch.no_grad():
        for inputs, targets in tqdm(valid_dl, desc=f"Epoch {epoch} - Valid"):
            inputs, targets = inputs.to(device), targets.to(device)
            loss = valid_batch(inputs.unsqueeze(1), targets)
            valid_loss.append(loss)
            
    current_loss = np.mean(valid_loss)
    print(f"epoch {epoch}/{n_epochs} - valid - loss: {current_loss}")
    valid_losses.append(current_loss)

    scheduler.step(current_loss)

    if current_loss > last_loss:
        trigger += 1
        print(f"No improvement. Patience: {trigger}/{patience}")
    else:
        trigger = 0
        last_loss = current_loss
        best_val_loss = current_loss
        
        # Save the best model
        current_lr = opt.param_groups[0]['lr']
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': cnn.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'train_loss': epoch_train_loss,
            'val_loss': current_loss,
            'best_val_loss': best_val_loss,
            'config': config,
            'learning_rate': current_lr,
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"🏆 Meilleur modèle sauvé à l'époque {epoch} avec validation loss: {current_loss:.6f}")

    # Log to wandb
    wandb.log({
        'epoch': epoch,
        'train_loss': epoch_train_loss,
        'val_loss': current_loss,
        'learning_rate': current_lr,
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None
    })

    epoch += 1

print(f"Training completed. Best validation loss: {best_val_loss:.6f}")

# Log training curves to WandB.
plt.figure(figsize=(10, 6))
plt.plot(range(start_epoch, len(train_losses) + start_epoch), train_losses, label='Training Loss')
plt.plot(range(start_epoch, len(valid_losses) + start_epoch), valid_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.yscale('log')  
plt.title('CNN LTT - Training and Validation Loss (Log Scale)')
plt.legend()
plt.grid(True, alpha=0.3)

wandb.log({"training_curves": wandb.Image(plt)})
plt.close()

# Load the best model for evaluation
if os.path.exists(checkpoint_path):
    print(f"Loading best model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cnn.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.6f}")

# Evaluation sur le test set  
print("\n" + "="*60)
print("                ÉVALUATION DU MODÈLE CNN_LTT")
print("="*60)

cnn.eval()
pred = [[] for _ in range(n_out)]
true_list = [[] for _ in range(n_out)]
with torch.no_grad():
    for inputs, targets in tqdm(test_dl, desc="Test evaluation"):
        inputs, targets = inputs.to(device), targets.to(device)
        output = cnn(inputs.unsqueeze(1))
        p = output.cpu().numpy()
        t = targets.cpu().numpy()
        for i in range(n_out):
            pred[i].extend(p[:, i])
            true_list[i].extend(t[:, i])

pred_np = np.array(pred)
true_vals = np.array(true_list)  # Convert to a NumPy array to simplify calculations

# De-rescale lambda1/lambda2/q01 predictions and targets for evaluation on the original scale
# The model was trained on rescaled targets [turnover, lambda1_rescaled, lambda2_rescaled, q01_rescaled]
test_norm_factors = param_df.iloc[test_ind]['norm_factor'].values
pred_unscaled = np.zeros_like(pred_np)
true_unscaled = np.zeros_like(true_vals)

pred_unscaled[0] = pred_np[0]
true_unscaled[0] = true_vals[0]
pred_unscaled[1] = pred_np[1] / test_norm_factors
pred_unscaled[2] = pred_np[2] / test_norm_factors
pred_unscaled[3] = pred_np[3] / test_norm_factors
true_unscaled[1] = true_vals[1] / test_norm_factors
true_unscaled[2] = true_vals[2] / test_norm_factors
true_unscaled[3] = true_vals[3] / test_norm_factors

pred_np = pred_unscaled
true_vals = true_unscaled
pred = [pred_np[i] for i in range(n_out)]
true_list = [true_vals[i] for i in range(n_out)]

# Parameter names for clear display
target_names = ["turnover", "lambda1", "lambda2", "q01"]
target_descriptions = [
    "Turnover (taux d'extinction moyen)",
    "Lambda1 (taux de spéciation état 1)", 
    "Lambda2 (taux de spéciation état 2)",
    "Q01 (taux de transition 0→1)"
]

print(f"\nNombre d'arbres testés: {len(pred[0])}")
print(f"Paramètres prédits: {', '.join(target_names)}")

# Calculate MAE for each parameter
print("\n" + "-"*60)
print("           ERREUR ABSOLUE MOYENNE (MAE) PAR PARAMÈTRE")
print("-"*60)
mae_values = []
for i in range(n_out):
    mae = np.mean(np.abs(np.array(pred[i]) - np.array(true_vals[i])))
    mae_values.append(mae)
    print(f"{target_descriptions[i]:40} | MAE: {mae:.6f}")

# Calculate mu1 and mu2 from the predictions and true values
pred_mu1 = np.array(pred[1]) * np.array(pred[0])  # lambda1 * turnover
pred_mu2 = np.array(pred[2]) * np.array(pred[0])  # lambda2 * turnover

true_mu1 = np.array(true_vals[1]) * np.array(true_vals[0])  # True mu1 values
true_mu2 = np.array(true_vals[2]) * np.array(true_vals[0])  # True mu2 values

# MAE pour mu1 et mu2
mae_mu1 = np.mean(np.abs(pred_mu1 - true_mu1))
mae_mu2 = np.mean(np.abs(pred_mu2 - true_mu2))

print("\n" + "-"*60)
print("           PARAMÈTRES DÉRIVÉS (CALCULÉS)")
print("-"*60)
print(f"{'Mu1 (taux extinction état 1)':40} | MAE: {mae_mu1:.6f}")
print(f"{'Mu2 (taux extinction état 2)':40} | MAE: {mae_mu2:.6f}")

# Calculate MRE for each parameter
print("\n" + "-"*60)
print("           ERREUR RELATIVE MOYENNE (MRE) PAR PARAMÈTRE")
print("-"*60)
mre_values = []
epsilon = 1e-10
for i in range(n_out):
    mre = np.mean(np.abs(np.array(pred[i]) - np.array(true_vals[i])) / (np.abs(np.array(true_vals[i])) + epsilon))
    mre_values.append(mre)
    print(f"{target_descriptions[i]:40} | MRE: {mre:.6f} ({mre*100:.2f}%)")

# MRE pour mu1 et mu2
mre_mu1 = np.mean(np.abs(pred_mu1 - true_mu1) / (np.abs(true_mu1) + epsilon))
mre_mu2 = np.mean(np.abs(pred_mu2 - true_mu2) / (np.abs(true_mu2) + epsilon))

print(f"{'Mu1 (taux extinction état 1)':40} | MRE: {mre_mu1:.6f} ({mre_mu1*100:.2f}%)")
print(f"{'Mu2 (taux extinction état 2)':40} | MRE: {mre_mu2:.6f} ({mre_mu2*100:.2f}%)")

# Overall MAE and MRE
overall_mae = np.mean(np.abs(pred_np - true_vals))
overall_mre = np.mean(np.abs(pred_np - true_vals) / (np.abs(true_vals) + epsilon))
print("\n" + "-"*60)
print("                    PERFORMANCES GLOBALES")
print("-"*60)
print(f"MAE moyenne sur tous les paramètres prédits: {overall_mae:.6f}")
print(f"MRE moyenne sur tous les paramètres prédits: {overall_mre:.6f} ({overall_mre*100:.2f}%)")

# Log essential metrics to wandb - clean and focused
essential_metrics = {
    # MAE for the 4 predicted parameters
    'mae_turnover': mae_values[0],
    'mae_lambda1': mae_values[1], 
    'mae_lambda2': mae_values[2],
    'mae_q01': mae_values[3],
    
    # MAE for the 2 derived parameters (mu1, mu2)
    'mae_mu1': mae_mu1,
    'mae_mu2': mae_mu2,
    
    # MRE for the 4 predicted parameters
    'mre_turnover': mre_values[0],
    'mre_lambda1': mre_values[1],
    'mre_lambda2': mre_values[2], 
    'mre_q01': mre_values[3],
    
    # MRE for the 2 derived parameters
    'mre_mu1': mre_mu1,
    'mre_mu2': mre_mu2,
    
    # Simple overall metrics
    'overall_mae': overall_mae,
    'overall_mre': overall_mre
}

# Log the key metrics to Wandb
wandb.log(essential_metrics)

# Save predictions and reference values.
pred_dir = args.prediction_dir
os.makedirs(pred_dir, exist_ok=True)
file_path = os.path.join(pred_dir, f"pred_bisse_CNN_ltt_{job_name}.npy")
true_path = os.path.join(pred_dir, "true_CNN_ltt.npy")
np.save(file_path, pred_np)
np.save(true_path, true_vals)

print(f"Predictions saved: {os.path.basename(file_path)}")
print(f"Reference values saved: {os.path.basename(true_path)}")

# Finalize wandb run
wandb.finish()
print("CNN LTT training and evaluation completed successfully!")
