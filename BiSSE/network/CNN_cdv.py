import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import pandas as pd
import pickle
from tqdm import tqdm # print progress bar 
import matplotlib.pyplot as plt # plot
import numpy as np
import wandb
import os
import argparse
import warnings
import sys
import random

# Reproducibility configuration
torch.manual_seed(113)
np.random.seed(113)
random.seed(113)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(113) 
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
warnings.filterwarnings("ignore")

# Jean Zay configuration
def parse_args():
    parser = argparse.ArgumentParser(description='CNN CBLV training for BiSSE on Jean Zay')
    parser.add_argument('--wandb-project', default='bisse-cnn-cblv', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name (auto-generated if None)')
    parser.add_argument('--checkpoint-dir', default='checkpoints/CNN_cblv', help='Directory to save checkpoints')
    parser.add_argument('--prediction-dir', default='prediction/CNN_cblv', help='Directory to save predictions and split indices')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', '--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--lr-scheduler', action='store_true', help='Use LR scheduler')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='Factor to reduce LR')
    parser.add_argument('--lr-patience', type=int, default=3, help='Patience for LR scheduler')
    parser.add_argument('--n-hidden', type=int, default=8, help='Number of hidden channels in first conv layer')
    parser.add_argument('--n-layers', type=int, default=4, help='Number of conv layers')
    parser.add_argument('--kernel-size', type=int, default=10, help='Kernel size for conv layers')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout probability')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='Weight decay for optimizer')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'adamw', 'sgd'], help='Optimizer type')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu, auto-detect if None)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate, do not train')
    parser.add_argument('--loss-type', default='mae', choices=['mae', 'weighted'], help='Type of loss function')
    parser.add_argument('--loss-weights', nargs=4, type=float, default=None, 
                        help='Weights for each parameter in weighted loss [turnover, lambda1, lambda2, q01]. If None, uses intelligent defaults based on parameter ranges')
    return parser.parse_args()

args = parse_args()


parameter_ranges = {
    'turnover': 1.0,     # range [0.0, 1.0] = 1.0
    'lambda1': 0.99,     # range [0.01, 1.0] = 0.99
    'lambda2': 0.999,    # range [0.001, 1.0] = 0.999 (approximation, depends on ratios)
    'q01': 0.0999        # Approximate range after rescaling by norm_factor: ~[0.0001*1, 0.1*3]
}

print("CBLV uses RESCALED parameters for training:")
print(f"  turnover: range ≈ {parameter_ranges['turnover']}")
print(f"  lambda1: range ≈ {parameter_ranges['lambda1']}")
print(f"  lambda2: range ≈ {parameter_ranges['lambda2']}")
print(f"  q01: range ≈ {parameter_ranges['q01']}")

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
    print("CBLV Rescaled ranges: turnover≈1.0, lambda1_rescaled≈3.0, lambda2_rescaled≈3.0, q01_rescaled≈0.3")
    print("Note: lambda1, lambda2, q01 are rescaled by norm_factor during CBLV preprocessing")
else:
    print(f"Using user-specified loss weights: {args.loss_weights}")
    print("Warning: Make sure your weights are appropriate for RESCALED parameters [turnover, lambda1_rescaled, lambda2_rescaled, q01_rescaled]")

# Device configuration
if args.device is None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device(args.device)

print(f"Using device: {device}")

# Create the directories required for Jean Zay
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
    'model': 'CNN_CBLV',
    'dataset': 'bisse_cblv',
    'loss_type': args.loss_type,
    'loss_weights': args.loss_weights,
    'lr_scheduler': 'ReduceLROnPlateau',
    'lr_factor': args.lr_factor,
    'lr_patience': args.lr_patience,
}

wandb.init(
    project=args.wandb_project,
    name=args.wandb_run_name,
    config=config,
    mode="offline"   # For Jean Zay
)

print("Chargement des données CBLV")
print("Chargement des données CDV 1500")

encoding_path = "big/"

all_cdv_data = []
all_param_data = []

# Define column names for BiSSE parameters
column_names = [
    'index', 'lambda1', 'lambda2', 'turnover', 'sampling_frac',
    'tree_size', 'mu1', 'mu2', 'net_rate1', 'net_rate2',
    'q01', 'q10', 'lambda2_ratio', 'q01_ratio'
]

def rename_columns(df, names):
    df = df.rename(columns={i: names[i] for i in df.columns})
    return df


# ---------------------------------------------------------
# Load data from all 11 files
# ---------------------------------------------------------

for i in range(1, 12):

    print(f"Loading file {i}/11...")

    # -------------------------
    # Parameters
    # -------------------------

    param_file = f"{encoding_path}output_params{i}.txt"

    param_df_i = pd.read_csv(
        param_file,
        sep='\t',
        header=None,
        index_col=0
    )

    param_df_i = rename_columns(param_df_i, column_names)


    # -------------------------
    # CDV encoding
    # -------------------------

    cdv_file = (
        f"{encoding_path}CDV/"
        f"CDV_1500_encoding{i}.csv"
    )

    cdv_df_i = pd.read_csv(
        cdv_file,
        sep="\t",
        header=None,
        index_col=0,
        skiprows=1
    )

    print(
        f"File {i}: "
        f"CDV shape = {cdv_df_i.shape}, "
        f"Params shape = {param_df_i.shape}"
    )


    # -------------------------
    # Reset indices
    # -------------------------

    cdv_df_i.reset_index(drop=True, inplace=True)
    param_df_i.reset_index(drop=True, inplace=True)


    # -----------------------------------------------------
    # Check that number of trees is identical
    # -----------------------------------------------------

    if len(cdv_df_i) != len(param_df_i):
        raise ValueError(
            f"File {i}: number of CDV encodings "
            f"({len(cdv_df_i)}) != number of parameter sets "
            f"({len(param_df_i)})"
        )

    if cdv_df_i.shape[1] != 1501:
        raise ValueError(
            f"File {i}: expected 1501 encoding columns "
            f"(id_0 ... id_1500), got {cdv_df_i.shape[1]}"
        )
    # -----------------------------------------------------
    # Extract normalization factor
    # -----------------------------------------------------

    # Columns:
    # 0:499      = internal-node CDV
    # 500:999    = tip CDV
    # 1000:1499  = tip states
    # 1500       = normalization factor

    norm_factor = cdv_df_i.iloc[:, -1].astype(float)
    param_df_i['norm_factor'] = norm_factor


    # -----------------------------------------------------
    # Rescale target parameters
    # -----------------------------------------------------

    param_df_i['lambda1_rescaled'] = (
        param_df_i['lambda1'] *
        param_df_i['norm_factor']
    )

    param_df_i['lambda2_rescaled'] = (
        param_df_i['lambda2'] *
        param_df_i['norm_factor']
    )

    param_df_i['q01_rescaled'] = (
        param_df_i['q01'] *
        param_df_i['norm_factor']
    )


    # -----------------------------------------------------
    # Remove normalization factor from CNN input
    # -----------------------------------------------------

    cdv_df_i = cdv_df_i.iloc[:, :-1]


    # -----------------------------------------------------
    # Add sampling fraction
    # -----------------------------------------------------

    sampling_frac = param_df_i['sampling_frac'].astype(float)

    sampling_features = pd.DataFrame(
        np.tile(sampling_frac.values[:, None], (1, 9)),
        columns=range(1500, 1509)
    )

    cdv_df_i = pd.concat(
        [cdv_df_i, sampling_features],
        axis=1
    )
    # -----------------------------------------------------
    # Rearrange the encoding for the CNN
    # -----------------------------------------------------

    # Current structure:
    #
    # 0:499      -> internal nodes
    # 500:999    -> tips
    # 1000:1499  -> tip states
    # 1500:1505  -> sampling fraction
    #
    # We want:
    #
    # internal nodes + sampling fraction
    # tips + states + sampling fraction
    #
    # so that the two parts correspond to the two CNN channels.



    # Internal-node CDV
    internal_coor = np.arange(0, 500)

    # Tip distances
    tips_coor = np.arange(500, 1000)

    # Tip states
    states_coor = np.arange(1000, 1500)


    # Sampling fraction
    samp_internal = np.array([1500, 1501, 1502])
    samp_tips = np.array([1503, 1504, 1505])
    samp_states = np.array([1506, 1507, 1508])


    # Add sampling fraction to each block
    internal_coor = np.append(
        internal_coor,
        samp_internal
    )

    tips_coor = np.append(
        tips_coor,
        samp_tips
    )

    states_coor = np.append(
        states_coor,
        samp_states
    )


    # Final order:
    # internal nodes | tips | states
    order_corr = np.concatenate([
        internal_coor,
        tips_coor,
        states_coor
    ])

    cdv_df_i = cdv_df_i.iloc[:, order_corr]


    print(
        f"File {i}: final CNN input shape = "
        f"{cdv_df_i.shape}"
    )


    all_cdv_data.append(cdv_df_i)
    all_param_data.append(param_df_i)


# ---------------------------------------------------------
# Combine all files
# ---------------------------------------------------------

print("Combining all data...")

df_cblv = pd.concat(
    all_cdv_data,
    ignore_index=True
)

param_df = pd.concat(
    all_param_data,
    ignore_index=True
)

print(
    f"Combined CBLV encoding shape: "
    f"{df_cblv.shape}"
)

print(
    f"Combined parameter data shape: "
    f"{param_df.shape}"
)

# Choice of the parameters to predict (using rescaled versions)
target_1 = "turnover"
target_2 = "lambda1_rescaled" 
target_3 = "lambda2_rescaled"
target_4 = "q01_rescaled"

# Select target parameters
targets_df = param_df[[target_1, target_2, target_3, target_4]]
true = torch.tensor(targets_df.values).float()

print("First few parameter values:")
print(targets_df.head())
print(f"Shape of parameter tensor: {true.shape}")
print(f"Target parameters: {target_1}, {target_2}, {target_3}, {target_4}")

n_trees = len(df_cblv)
print(f"Total number of trees: {n_trees}")

# Use exactly 100,000 samples like in MLP_ss.py
if n_trees > 100000:
    print(f"Using first 100,000 samples out of {n_trees}")
    df_cblv = df_cblv.iloc[:100000]
    param_df = param_df.iloc[:100000]
    targets_df = targets_df.iloc[:100000]
    true = true[:100000]
    n_trees = 100000
    print(f"Final dataset size: {n_trees}")

# Division of the dataset into training, validation and test sets
train_ratio = 0.9
valid_ratio = 0.05
test_ratio = 0.05

n_train = int(train_ratio * n_trees)
n_valid = int(valid_ratio * n_trees)
n_test = n_trees - n_train - n_valid

print(f"Dataset split: Train={n_train}, Valid={n_valid}, Test={n_test}")

# Choosing the tree indices for training, validation and test randomly
ind = np.arange(0, n_trees)
np.random.shuffle(ind)

train_ind = ind[0:n_train]
valid_ind = ind[n_train:n_train + n_valid]
test_ind = ind[n_train + n_valid:]

# Save test indices for consistency
np.save(os.path.join(args.prediction_dir, "test_indices_bisse_cnn_cblv.npy"), test_ind)
np.save(os.path.join(args.prediction_dir, "train_indices_bisse_cnn_cblv.npy"), train_ind)
np.save(os.path.join(args.prediction_dir, "valid_indices_bisse_cnn_cblv.npy"), valid_ind)

# Prepare features for CNN processing
features = df_cblv

# Convert dataframe to tensor
inputs_tensor = torch.tensor(features.values).float()
print(f"Input tensor shape: {inputs_tensor.shape}")

# Split inputs and targets  
train_inputs = inputs_tensor[train_ind]
valid_inputs = inputs_tensor[valid_ind] 
test_inputs = inputs_tensor[test_ind]

train_targets = true[train_ind]
valid_targets = true[valid_ind]
test_targets = true[test_ind]

print(f"Training set shape: {train_inputs.shape}")
print(f"Validation set shape: {valid_inputs.shape}")
print(f"Test set shape: {test_inputs.shape}")

batch_size_max = args.batch_size

# Create datasets and dataloaders
train_dataset = TensorDataset(train_inputs, train_targets)
valid_dataset = TensorDataset(valid_inputs, valid_targets)
test_dataset = TensorDataset(test_inputs, test_targets)

train_dl = DataLoader(train_dataset, batch_size=batch_size_max, shuffle=True)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size_max, shuffle=False)
test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)
# Build the neural network
n_input = features.shape[1]  # Use features instead of df_cblv after processing
print(f"Number of input features: {n_input}")
n_out = 4  # 4 parameters to predict (turnover, lambda1, lambda2, q01)
n_hidden = args.n_hidden
p_dropout = args.dropout
n_epochs = args.epochs
patience = args.patience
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

        self.n_seq = n_input // 3
        self.n_layer = n_layer

        self.conv_layers = nn.ModuleList()
        
  
        self.conv_layers.append(
            nn.Conv1d(in_channels=3, out_channels=n_hidden, kernel_size=ker_size)
        )

        current_channels = n_hidden
        for i in range(1, n_layer):
            next_channels = current_channels * 2
            self.conv_layers.append(
                nn.Conv1d(in_channels=current_channels, out_channels=next_channels, kernel_size=ker_size)
            )
            current_channels = next_channels

        n_flatten = self.compute_dim_output_flatten_cnn(self.n_seq, n_layer, ker_size)
        final_channels = n_hidden * (2 ** (n_layer - 1))
        
        self.fc1 = nn.Linear(in_features=n_flatten * final_channels, out_features=100)
        self.fc2 = nn.Linear(in_features=100, out_features=n_out)
        self.dropout = nn.Dropout(p=p_dropout)

    def forward(self, x):
        # Reshape input to (batch_size, n_seq, 2) then transpose for Conv1d
        batch_size = x.size(0)
        x = x.view(batch_size, self.n_seq, 3)  # Reshape to (batch, seq_len, channels)
        x = x.transpose(1, 2)  # Transpose to (batch, channels, seq_len) for Conv1d

        # Apply all conv layers with ReLU, dropout, and pooling
        for i, conv_layer in enumerate(self.conv_layers):
            x = F.relu(conv_layer(x))
            x = self.dropout(x)  
            x = F.avg_pool1d(x, kernel_size=2)
        
        # Flatten and apply fully connected layers
        x = x.view(x.size(0), -1)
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

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=args.lr_factor, patience=args.lr_patience, verbose=True)


print(f"Using optimizer: {optimizer_type}")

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
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    print(f"Resumed from epoch {start_epoch}, best val loss: {best_val_loss:.6f}")

# Skip training if eval-only mode
if args.eval_only:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path} for evaluation")
    print("Loading best model for evaluation...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cnn.load_state_dict(checkpoint['model_state_dict'])
    print("Skipping training, proceeding to test evaluation...")

    # Evaluate directly on the test set and save the results
    print("\n" + "="*60)
    print("                ÉVALUATION DU MODÈLE CNN CBLV")
    print("="*60)

    cnn.eval()
    pred = [[] for _ in range(n_out)]
    true_vals = [[] for _ in range(n_out)]  # Store the true values
    with torch.no_grad():
        for inputs, targets in tqdm(test_dl, desc="Évaluation"):
            inputs, targets = inputs.to(device), targets.to(device)
            output = cnn(inputs.to(device))
            p = output.cpu().numpy()
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_vals[i].extend(targets[:, i].cpu().numpy())

    pred_np = np.array(pred)
    true_vals = np.array(true_vals)

        # Use test indices' norm_factors for de-rescaling
    test_norm_factors = param_df.iloc[test_ind]['norm_factor'].values

    pred_unscaled = pred_np.copy()
    true_unscaled = true_vals.copy()
    pred_unscaled[1] = pred_np[1] / test_norm_factors
    pred_unscaled[2] = pred_np[2] / test_norm_factors
    pred_unscaled[3] = pred_np[3] / test_norm_factors

    true_unscaled[1] = true_vals[1] / test_norm_factors
    true_unscaled[2] = true_vals[2] / test_norm_factors
    true_unscaled[3] = true_vals[3] / test_norm_factors

    pred_np = pred_unscaled
    true_vals = true_unscaled


    pred_dir = os.path.join(args.prediction_dir, "test")
    os.makedirs(pred_dir, exist_ok=True)

    file_path = os.path.join(pred_dir, f"pred_bisse_CNN_cblv_test_{job_name}.npy")
    true_path = os.path.join(pred_dir, "true_CNN_cblv_test.npy")

    np.save(file_path, pred_np)
    np.save(true_path, true_vals)

    print(f"Predictions saved to: {os.path.basename(file_path)}")
    print(f"True values saved to: {os.path.basename(true_path)}")
    wandb.finish()
    sys.exit(0)

else:
    print("Starting training...")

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

# Training loop
if not args.eval_only:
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
            loss = train_batch(inputs, targets)
            train_loss.append(loss)
        
        epoch_train_loss = np.mean(train_loss)
        print(f"epoch {epoch}/{n_epochs} - train - loss: {epoch_train_loss}")
        train_losses.append(epoch_train_loss)

        cnn.eval()
        valid_loss = []
        with torch.no_grad():
            for inputs, targets in tqdm(valid_dl, desc=f"Epoch {epoch} - Valid"):
                inputs, targets = inputs.to(device), targets.to(device)
                loss = valid_batch(inputs, targets)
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

    # Save training curves plot as PDF and to wandb
    plt.figure(figsize=(10, 6))
    plt.plot(range(start_epoch, len(train_losses) + start_epoch), train_losses, label='Training Loss')
    plt.plot(range(start_epoch, len(valid_losses) + start_epoch), valid_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')  
    plt.title('CNN CBLV - Training and Validation Loss (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    # Also send to wandb
    wandb.log({"training_curves": wandb.Image(plt)})
    plt.close()


# Load the best model for evaluation
if os.path.exists(checkpoint_path):
    print(f"Loading best model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cnn.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.6f}")

# Évaluation sur le test set
print("\n" + "="*60)
print("                ÉVALUATION DU MODÈLE CNN CBLV")
print("="*60)

cnn.eval()
pred = [[] for _ in range(n_out)]
true_vals = [[] for _ in range(n_out)]  # Store the true values
with torch.no_grad():
    for inputs, targets in tqdm(test_dl, desc="Évaluation"):
        inputs, targets = inputs.to(device), targets.to(device)
        output = cnn(inputs.to(device))
        p = output.cpu().numpy()
        for i in range(n_out):
            pred[i].extend(p[:, i])
            true_vals[i].extend(targets[:, i].cpu().numpy())

# Convert to numpy arrays for easier manipulation
pred_np = np.array(pred)
true_vals = np.array(true_vals)

# IMPORTANT: Rescale the predictions back to the original parameter values
print("Dé-rescaling des prédictions vers les vrais paramètres...")

# To undo rescaling, we need the normalization factors for each test tree
test_norm_factors = param_df.iloc[test_ind]['norm_factor'].values

# Undo rescaling by dividing by the normalization factor
pred_unscaled = pred_np.copy()
true_unscaled = true_vals.copy()

# Indices: 0=turnover (not rescaled), 1=lambda1_rescaled, 2=lambda2_rescaled, 3=q01_rescaled
pred_unscaled[1] = pred_np[1] / test_norm_factors  # lambda1_rescaled -> lambda1
pred_unscaled[2] = pred_np[2] / test_norm_factors  # lambda2_rescaled -> lambda2  
pred_unscaled[3] = pred_np[3] / test_norm_factors  # q01_rescaled -> q01

true_unscaled[1] = true_vals[1] / test_norm_factors  # True lambda1 values
true_unscaled[2] = true_vals[2] / test_norm_factors  # True lambda2 values
true_unscaled[3] = true_vals[3] / test_norm_factors  # True q01 values

# Use the unscaled values for evaluation
pred_np = pred_unscaled
true_vals = true_unscaled

print("Dé-rescaling terminé. Évaluation sur les vrais paramètres.")

# Parameter names for clear display (now the original parameter values)
target_names = ["turnover", "lambda1", "lambda2", "q01"]
target_descriptions = [
    "Turnover (taux d'extinction moyen)",
    "Lambda1 (taux de spéciation état 1)", 
    "Lambda2 (taux de spéciation état 2)",
    "Q01 (taux de transition 0→1)"
]

print(f"\nNombre d'arbres testés: {len(pred_np[0])}")
print(f"Paramètres évalués: {', '.join(target_names)} (vrais paramètres)")

# Calculate mu1 and mu2 from the unscaled predictions and true values (up front)
pred_mu1 = pred_np[1] * pred_np[0]  # lambda1 * turnover
pred_mu2 = pred_np[2] * pred_np[0]  # lambda2 * turnover

true_mu1 = true_vals[1] * true_vals[0]  # True mu1 values
true_mu2 = true_vals[2] * true_vals[0]  # True mu2 values

# Calculate MAE for each parameter
print("\n" + "-"*60)
print("           ERREUR ABSOLUE MOYENNE (MAE) PAR PARAMÈTRE")
print("-"*60)
mae_values = []
for i in range(n_out):
    mae = np.mean(np.abs(np.array(pred_np[i]) - np.array(true_vals[i])))
    mae_values.append(mae)
    print(f"{target_descriptions[i]:40} | MAE: {mae:.6f}")

# MAE pour mu1 et mu2
mae_mu1 = np.mean(np.abs(pred_mu1 - true_mu1))
mae_mu2 = np.mean(np.abs(pred_mu2 - true_mu2))

print(f"{'Mu1 (taux extinction état 1)':40} | MAE: {mae_mu1:.6f}")
print(f"{'Mu2 (taux extinction état 2)':40} | MAE: {mae_mu2:.6f}")

# Calculate MRE for each parameter
print("\n" + "-"*60)
print("           ERREUR RELATIVE MOYENNE (MRE) PAR PARAMÈTRE")
print("-"*60)
mre_values = []
epsilon = 1e-10
for i in range(n_out):
    mre = np.mean(np.abs(np.array(pred_np[i]) - np.array(true_vals[i])) / (np.abs(np.array(true_vals[i])) + epsilon))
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

pred_dir = args.prediction_dir
os.makedirs(pred_dir, exist_ok=True)

# Build the filename using the job_name
file_path = os.path.join(pred_dir, f"pred_bisse_CNN_cblv_{job_name}.npy")

np.save(file_path, pred_np)
true_path = os.path.join(pred_dir, "true_CNN_cblv.npy")
np.save(true_path, true_vals)

print(f"Predictions saved: {os.path.basename(file_path)}")
print(f"Reference values saved: {os.path.basename(true_path)}")

# Finalize wandb run
wandb.finish()
print("CNN CBLV training and evaluation completed successfully!")
