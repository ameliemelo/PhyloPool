import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from tqdm import tqdm # print progress bar 
import matplotlib.pyplot as plt # plot
import wandb
import os
import argparse

torch.manual_seed(113)
np.random.seed(113)
import sys 

def parse_args():
    parser = argparse.ArgumentParser(description='MLP Summary Statistics training for BiSSE')
    parser.add_argument('--wandb-project', default='bisse-mlp-ss', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name')
    parser.add_argument('--checkpoint-dir', default='checkpoints/MLP_ss', help='Directory to save checkpoints')
    parser.add_argument('--data-dir', default='creation_bisse/big', help='Directory containing summary statistics and parameters')
    parser.add_argument('--prediction-dir', default='prediction/MLP_ss', help='Directory to save predictions and split indices')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', '--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='Factor to reduce LR')
    parser.add_argument('--lr-patience', type=int, default=3, help='Patience for LR scheduler')
    parser.add_argument('--hidden-size', type=int, default=100, help='Hidden layer size')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout probability')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='Weight decay for optimizer')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'adamw', 'sgd'], help='Optimizer type')
    parser.add_argument('--lr-scheduler', default='none', choices=['none', 'cosine', 'step', 'plateau'], help='Learning rate scheduler')
    parser.add_argument('--n-layers', type=int, default=5, help='Number of hidden layers')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate on the test set and stop')
    parser.add_argument('--loss-type', default='mae', choices=['mae', 'weighted'], help='Type of loss function')
    parser.add_argument('--loss-weights', nargs=4, type=float, default=None, 
                        help='Weights for each parameter in weighted loss [turnover, lambda1, lambda2, q01]. If None, uses intelligent defaults based on parameter ranges')
    return parser.parse_args()

args = parse_args()

# Define intelligent default weights based on parameter ranges
# These weights normalize the loss by dividing by each parameter's range
# This ensures that a 10% error has the same weight regardless of parameter scale
parameter_ranges = {
    'turnover': 1.0,     # range [0.0, 1.0] = 1.0
    'lambda1': 0.99,     # range [0.01, 1.0] = 0.99
    'lambda2': 0.999,    # range [0.001, 1.0] = 0.999 (approximation, depends on ratios)
    'q01': 0.0999        # range [0.0001, 0.1] = 0.0999 (approximation, depends on ratios)
}

default_loss_weights = [
    1.0 / parameter_ranges['turnover'],  # 1.0 / 1.0 = 1.0
    1.0 / parameter_ranges['lambda1'],   # 1.0 / 0.99 ≈ 1.01
    1.0 / parameter_ranges['lambda2'],   # 1.0 / 0.999 ≈ 1.001 (but lambda2 can be much smaller)
    1.0 / parameter_ranges['q01']        # 1.0 / 0.0999 ≈ 10.01
]


# Use default weights if none provided
if args.loss_weights is None:
    args.loss_weights = default_loss_weights
    print(f"Using intelligent default loss weights (1/range): {args.loss_weights}")
    print("Normalization: weight = 1/parameter_range to equalize relative errors")
    print("Ranges: turnover≈1.0, lambda1≈1.0, lambda2≈0.2, q01≈0.1")
else:
    print(f"Using user-specified loss weights: {args.loss_weights}")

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
    'hidden_size': args.hidden_size,
    'dropout': args.dropout,
    'weight_decay': args.weight_decay,
    'optimizer': args.optimizer,
    'lr_scheduler': args.lr_scheduler,
    'n_layers': args.n_layers,
    'device': str(device),
    'model': 'MLP_SS',
    'dataset': 'BiSSE_summary_stats',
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
    mode="offline"
)

print("Chargement des données")

# Load summary-statistic features.
encoding_path = os.path.join(args.data_dir, "ss")
file_names = [
    "bisse_summary_stats1.csv",
    "bisse_summary_stats2.csv",
    "bisse_summary_stats3.csv",
    "bisse_summary_stats4.csv",
    "bisse_summary_stats5.csv",
    "bisse_summary_stats6.csv",
    "bisse_summary_stats7.csv",
    "bisse_summary_stats8.csv",
    "bisse_summary_stats9.csv",
    "bisse_summary_stats10.csv",
    "bisse_summary_stats11.csv"
]
target_samples = 100000

drop_cols = ["lambda0", "lambda1", "mu0", "mu1", "q01", "q10"]

df_list = []
total_samples = 0

print("Loading summary + chain features...")

for i, fname in enumerate(file_names, start=1):

    print(f"\nLoading file {i}/11")

    # -------------------------
    # load main summary stats
    # -------------------------
    sum_path = os.path.join(encoding_path, fname)
    df_sum = pd.read_csv(sum_path)

    # drop unwanted columns
    df_sum = df_sum.drop(columns=drop_cols, errors="ignore")

    # -------------------------
    # load chain features
    # -------------------------
    chain_path = os.path.join(encoding_path, f"chains_output_trees{i}.csv")
    df_chain = pd.read_csv(chain_path)

    # safety check
    if len(df_sum) != len(df_chain):
        raise ValueError(
            f"Mismatch in file {i}: "
            f"summary={len(df_sum)} vs chains={len(df_chain)}"
        )

    # -------------------------
    # merge horizontally
    # -------------------------
    df = pd.concat([df_sum.reset_index(drop=True),
                    df_chain.reset_index(drop=True)], axis=1)
    print(df.shape)

    df_list.append(df)

    total_samples += len(df)

    print(f"  final shape: {df.shape}")

print(f"\nTotal samples before trim: {total_samples}")

# -------------------------
# trim to exactly 100k
# -------------------------
df_sumstat = pd.concat(df_list, ignore_index=True)

if len(df_sumstat) < target_samples:
    raise ValueError(f"Not enough samples: {len(df_sumstat)}")

df_sumstat = df_sumstat.head(target_samples)

chain_cols = df_chain.columns


print(f"\nFinal shape: {df_sumstat.shape}")
print(f"Total samples: {len(df_sumstat)}")

# -------------------------
# NaN check
# -------------------------
if df_sumstat.isnull().sum().sum() > 0:
    print("Warning: NaNs found")
    print(df_sumstat.isnull().sum()[df_sumstat.isnull().sum() > 0])

print(df_sumstat.head())

n_trees = len(df_sumstat)

# Division of the dataset into training, validation and test sets
n_train = int(0.9* n_trees )
n_valid = int(0.05 * n_trees )
n_test = n_trees  - n_train - n_valid

print(f"Total number of trees in train : {n_train}")
# Choosing the tree indices for training, validation and test randomly 
ind = np.arange(0, n_trees) 
np.random.shuffle(ind) 

train_ind = ind[0:n_train]  
valid_ind = ind[n_train:n_train + n_valid]  
test_ind  = ind[n_train + n_valid:] 


chain_scale = df_sumstat.loc[train_ind, chain_cols].std().replace(0, 1)
df_sumstat.loc[:, chain_cols] = df_sumstat.loc[:, chain_cols].div(chain_scale)

np.save(os.path.join(args.prediction_dir, "test_indices_bisse_mlp.npy"), test_ind)
np.save(os.path.join(args.prediction_dir, "valid_indices_bisse_mlp.npy"), valid_ind)
np.save(os.path.join(args.prediction_dir, "train_indices_bisse_mlp.npy"), train_ind)

param_base_path = args.data_dir
param_file_names = [
    "output_params1.txt",
    "output_params2.txt",
    "output_params3.txt",
    "output_params4.txt",
    "output_params5.txt",
    "output_params6.txt",
    "output_params7.txt",
    "output_params8.txt",
    "output_params9.txt",
    "output_params10.txt",
    "output_params11.txt"
]
param_file_paths = [os.path.join(param_base_path, file_name) for file_name in param_file_names]

# Loading parameter files to match exactly 100,000 samples
print("Loading parameter files to get exactly 100,000 samples...")
param_df_list = []
total_param_samples = 0
target_param_samples = 100000

# Load the first 10 complete files
for i in range(10):
    param_file_path = param_file_paths[i]
    print(f"Loading parameter file {i+1}/10: {param_file_path}")
    param_df_temp = pd.read_csv(param_file_path, sep='\t', header=None, index_col=0)
    param_df_list.append(param_df_temp)
    total_param_samples += len(param_df_temp)
    print(f"  Shape: {param_df_temp.shape}")

print(f"Total from first 10 parameter files: {total_param_samples} samples")

# Calculate how many rows to take from the 11th file
remaining_param_samples = target_param_samples - total_param_samples
print(f"Need {remaining_param_samples} samples from parameter file 11")

# Partially load the 11th parameter file
param_file_path = param_file_paths[10]
print(f"Loading partial parameter file 11/11: {param_file_path} (first {remaining_param_samples} rows)")
param_df_temp = pd.read_csv(param_file_path, sep='\t', header=None, index_col=0)
# Take only the required number of rows
param_df_temp = param_df_temp.head(remaining_param_samples)
param_df_list.append(param_df_temp)
total_param_samples += len(param_df_temp)
print(f"  Shape: {param_df_temp.shape}")

# Concatenate all parameter DataFrames
param_df = pd.concat(param_df_list, ignore_index=True)
print(f"Final parameter shape: {param_df.shape}")
print(f"Total parameter samples: {len(param_df)}")

# Check that there are exactly 100,000 parameters
# Define column names for BiSSE parameters
column_names = ['index', 'lambda1', 'lambda2', 'turnover', 'sampling_frac', 'tree_size', 'mu1', 'mu2', 'net_rate1', 'net_rate2', 'q01', 'q10', 'lambda2_ratio', 'q01_ratio']

# Function for renaming columns
def rename_columns(df, names):
    df = df.rename(columns={i: names[i] for i in range(len(names))})
    return df

param_df = rename_columns(param_df, column_names)

# Add sampling fraction from parameters to the summary statistics features
# Each graph has a sampling fraction (sampling_frac) stored in param_df; we
# append it as an additional feature column so the MLP receives it as input.
if 'sampling_frac' in param_df.columns:
    # Ensure shapes align and add as float
    try:
        df_sumstat['sampling_frac'] = param_df['sampling_frac'].astype(float).values
        print("Added 'sampling_frac' to summary statistics features. New shape:", df_sumstat.shape)
        # Print a small sample and the columns to verify the new feature was added
        print("First rows of df_sumstat after adding sampling_frac:")
        print(df_sumstat.head())
        print("Columns in df_sumstat:", list(df_sumstat.columns))
    except Exception as e:
        raise RuntimeError(f"Failed to append sampling_frac to summary stats: {e}")
else:
    raise KeyError("'sampling_frac' column not found in param_df; cannot add sampling fraction to features")

# Choice of the parameters to predict (same as the other code)
target_1 = "turnover"
target_2 = "lambda1"
target_3 = "lambda2"  
target_4 = "q01"

# Select target parameters - using 4 targets like in the other code
targets_df = param_df[[target_1, target_2, target_3, target_4]]
true = torch.tensor(targets_df.values).float()

print("First few parameter values:")
print(targets_df.head())

print(f"Shape of parameter tensor: {true.shape}")
print(f"Target parameters: {target_1}, {target_2}, {target_3}, {target_4}")

train_targets = true[train_ind].to(device)
valid_targets = true[valid_ind].to(device)
test_targets = true[test_ind].to(device)

batch_size_max = args.batch_size

train_inputs = torch.tensor(df_sumstat.iloc[train_ind].values).float().to(device)
valid_inputs = torch.tensor(df_sumstat.iloc[valid_ind].values).float().to(device)
test_inputs= torch.tensor(df_sumstat.iloc[test_ind].values).float().to(device)


train_dataset = TensorDataset(train_inputs, train_targets)
valid_dataset = TensorDataset(valid_inputs, valid_targets)
test_dataset = TensorDataset(test_inputs, test_targets)

train_dl = DataLoader(train_dataset, batch_size=batch_size_max, shuffle=True)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size_max, shuffle=False)
test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)


# Build the neural network

n_in = df_sumstat.shape[1]
print(f"Number of input features: {n_in}")
n_out = 4
n_hidden = config['hidden_size']  # number of neurons in the hidden layers
p_dropout = config['dropout']  # dropout probability
n_layers = config['n_layers']  # number of hidden layers
n_epochs = args.epochs # maximum number of epochs for the training
patience = args.patience # patience of the early stopping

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

class SS_DNN(nn.Module):
    def __init__(self, n_in, n_out, n_hidden, p_dropout, n_layers=5):
        super(SS_DNN, self).__init__()
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(nn.Linear(n_in, n_hidden))
        
        # Hidden layers
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_hidden, n_hidden))
        
        # Output layer
        self.output_layer = nn.Linear(n_hidden, n_out)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p_dropout)
        self.n_layers = n_layers

    def forward(self, x):
        # Pass through all hidden layers
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = self.relu(x)
            if i < self.n_layers - 1:  # Don't apply dropout to last hidden layer
                x = self.dropout(x)
        
        # Output layer (no activation)
        x = self.output_layer(x)
        return x

dnn = SS_DNN(n_in, n_out, n_hidden, p_dropout, n_layers).to(device)
num_params = sum(p.numel() for p in dnn.parameters() if p.requires_grad)
print(f"Number of parameters in the model : {num_params}")
print(f"Model architecture: {n_layers} hidden layers of size {n_hidden}")

wandb.log({"model_parameters": num_params})

learning_rate = config['learning_rate']
weight_decay = config['weight_decay']
optimizer_type = config['optimizer'] 
betas = (0.9, 0.999)
eps = 1e-08
amsgrad = False

# Create optimizer based on type
if optimizer_type == 'adam':
    opt = torch.optim.Adam(dnn.parameters(), lr=learning_rate, betas=betas, eps=eps, 
                     weight_decay=weight_decay, amsgrad=amsgrad)
else:
    raise ValueError(f"Unsupported optimizer: {optimizer_type}")

print(f"Using optimizer: {optimizer_type}")

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=args.lr_factor, patience=args.lr_patience, verbose=True)


num_params = sum(p.numel() for p in dnn.parameters() if p.requires_grad)
print(f"Number of parameters in the model: {num_params}")
# Log model info to wandb
wandb.log({"model_parameters": num_params})

# Define loss function based on type
if config['loss_type'] == 'mae':
    loss_fn = nn.L1Loss()
    print("Using MAE (L1) loss function")
elif config['loss_type'] == 'weighted':
    loss_fn = WeightedL1Loss(config['loss_weights'])
    print(f"Using Weighted L1 loss function with weights: {config['loss_weights']}")
    print(f"Parameter weights - turnover: {config['loss_weights'][0]}, lambda1: {config['loss_weights'][1]}, lambda2: {config['loss_weights'][2]}, q01: {config['loss_weights'][3]}")
else:
    raise ValueError(f"Unsupported loss type: {config['loss_type']}")

# Checkpoint handling
start_epoch = 1
best_val_loss = float('inf')
import os

job_name = os.environ.get("SLURM_JOB_NAME", "default_run")
print("SLURM_JOB_NAME =", job_name)
checkpoint_path = os.path.join(
    args.checkpoint_dir,
    f"{job_name}_best.pth"
)
if args.resume and os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    dnn.load_state_dict(checkpoint['model_state_dict'])
    opt.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    print(f"Resuming from epoch {start_epoch}, best val loss: {best_val_loss:.6f}")

# Evaluation only on the test set
if args.eval_only:
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}")
        wandb.finish()
        sys.exit(1)

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    dnn.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint.get('val_loss', 'N/A')}")

    dnn.eval()
    pred = [[] for _ in range(n_out)]
    true_list = [[] for _ in range(n_out)]

    with torch.no_grad():
        for inputs, targets in tqdm(test_dl, desc="Evaluation test set"):
            inputs, targets = inputs.to(device), targets.to(device)
            output = dnn(inputs)
            p = output.cpu().numpy()
            t = targets.cpu().numpy()
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_list[i].extend(t[:, i])

    pred_array = np.array(pred)
    true_array = np.array(true_list)

    pred_dir = os.path.join(args.prediction_dir, "test")
    os.makedirs(pred_dir, exist_ok=True)

    pred_path = os.path.join(pred_dir, f"pred_bisse_MLP_ss_test_{job_name}.npy")
    true_path = os.path.join(pred_dir, "true_MLP_ss_test.npy")
    np.save(pred_path, pred_array)
    np.save(true_path, true_array)

    print(f"Predictions saved: {os.path.basename(pred_path)}")
    print(f"Reference values saved: {os.path.basename(true_path)}")
    wandb.finish()
    sys.exit(0)

# Training
def train_batch(inputs, targets):
    opt.zero_grad()
    outputs = dnn(inputs)
    # print(f"Outputs: {outputs}")
    loss = loss_fn(outputs, targets)
    loss.backward()
    opt.step()
    return loss.item()


# Validation
def valid_batch(inputs, targets):
    outputs = dnn(inputs)
    loss = loss_fn(outputs, targets)
    return loss.item()



epoch = start_epoch
trigger = 0
last_loss = best_val_loss
train_losses = []
valid_losses = []

print(f"Starting training from epoch {epoch}")

while epoch < n_epochs and trigger < patience:
    dnn.train()
    train_loss = []
    for inputs, targets in tqdm(train_dl, desc=f"Epoch {epoch} - Train"):
        inputs, targets = inputs.to(device), targets.to(device)
        loss = train_batch(inputs, targets)
        train_loss.append(loss)
    
    epoch_train_loss = np.mean(train_loss)
    print(f"epoch {epoch}/{n_epochs} - train - loss: {epoch_train_loss}")
    train_losses.append(epoch_train_loss)

    dnn.eval()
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
            'model_state_dict': dnn.state_dict(),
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
plt.title('Training and Validation Loss (Log Scale)')
plt.legend()
plt.grid(True, alpha=0.3)
# Also send to wandb
wandb.log({"training_curves": wandb.Image(plt)})
plt.close()


# Load the best model for evaluation
if os.path.exists(checkpoint_path):
    print(f"Loading best model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    dnn.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.6f}")

#Evaluation

print("\n" + "="*60)
print("                ÉVALUATION DU MODÈLE MLP")
print("="*60)

dnn.eval()
pred = [[] for _ in range(n_out)]
true_list = [[] for _ in range(n_out)]  # Store the true values
with torch.no_grad():
    for inputs, targets in tqdm(test_dl, desc="Test evaluation"):
        inputs, targets = inputs.to(device), targets.to(device)
        output = dnn(inputs.to(device))
        p = output.cpu().numpy()
        for i in range(n_out):
            pred[i].extend(p[:, i])
            true_list[i].extend(targets[:, i].cpu().numpy())

pred_np = np.array(pred)
true_vals = np.array(true_list)  # Convert to a NumPy array to simplify calculations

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

pred_dir = args.prediction_dir
os.makedirs(pred_dir, exist_ok=True)
file_path = os.path.join(pred_dir, f"pred_bisse_MLP_ss_{job_name}.npy")
true_path = os.path.join(pred_dir, "true_MLP_ss.npy")
np.save(file_path, pred_np)
np.save(true_path, true_vals)

print(f"Predictions saved: {os.path.basename(file_path)}")
print(f"Reference values saved: {os.path.basename(true_path)}")

# Finalize wandb run
wandb.finish()
print("Wandb run completed successfully!")
