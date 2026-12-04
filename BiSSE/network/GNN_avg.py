

import torch
from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool, GINConv
import torch_geometric
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
import os
os.environ['TORCH_USE_CUDA_DSA'] = '1'

import random
import matplotlib.pyplot as plt
import sys
import argparse
import wandb

random.seed(113)
np.random.seed(113)
torch.manual_seed(113)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(113) 
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
torch.use_deterministic_algorithms(False)
torch_geometric.seed_everything(113)


def parse_args():
    parser = argparse.ArgumentParser(description='GNN Average training for BiSSE')
    parser.add_argument('--wandb-project', default='bisse-gnn-avg', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name (auto-generated if None)')
    parser.add_argument('--checkpoint-dir', default='checkpoints/GNN_avg', help='Directory to save checkpoints')
    parser.add_argument('--data-dir', default='creation_bisse/big', help='Directory containing graph encodings and parameters')
    parser.add_argument('--prediction-dir', default='prediction/GNN_avg', help='Directory to save predictions and split indices')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='Weight decay for optimizer')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'adamw', 'sgd'], help='Optimizer type')
    parser.add_argument('--lr-scheduler', action='store_true', help='Use LR scheduler')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='Factor to reduce LR')
    parser.add_argument('--lr-patience', type=int, default=3, help='Patience for LR scheduler')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu, auto-detect if None)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate, do not train')
    parser.add_argument('--loss-type', default='mae', choices=['mae', 'weighted'], help='Type of loss function')
    parser.add_argument('--loss-weights', nargs=4, type=float, default=None, 
                        help='Weights for each parameter in weighted loss [turnover, lambda1, lambda2, q01]. If None, uses intelligent defaults based on parameter ranges')
    parser.add_argument('--residual', action='store_true', help='Use residual connections in GNN layers')
    
    # Architecture parameters for GNN
    parser.add_argument('--hidden-size', type=int, default=128, help='Hidden layer size')
    parser.add_argument('--n-gcn', type=int, default=3, help='Number of graph convolution layers')
    parser.add_argument('--gcn-type', default='gcn', choices=['gcn', 'gin'], help='Type of graph convolution layer')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')

    return parser.parse_args()

args = parse_args()

# Define loss weights based on the rescaled target ranges.
parameter_ranges = {
    'turnover': 1.0,     # range [0.0, 1.0] = 1.0 (not rescaled)
    'lambda1': 0.99,     # range [0.01, 1.0] = 0.99 (approximation after rescaling by norm_factor)
    'lambda2': 0.999,    # range [0.001, 1.0] = 0.999 (approximation after rescaling by norm_factor)
    'q01': 0.0999        # Approximate range after rescaling by norm_factor: ~[0.0001*1, 0.1*3]
}

print("GNN_avg uses RESCALED parameters for training:")
print(f"  turnover: range ≈ {parameter_ranges['turnover']}")
print(f"  lambda1_rescaled: range ≈ {parameter_ranges['lambda1']}")
print(f"  lambda2_rescaled: range ≈ {parameter_ranges['lambda2']}")
print(f"  q01_rescaled: range ≈ {parameter_ranges['q01']}")

default_loss_weights = [
    1.0 / parameter_ranges['turnover'],  # 1.0 / 1.0 = 1.0
    1.0 / parameter_ranges['lambda1'],   # 1.0 / 0.99 ≈ 1.01
    1.0 / parameter_ranges['lambda2'],   # 1.0 / 0.999 ≈ 1.001 (but lambda2 can be much smaller)
    1.0 / parameter_ranges['q01']        # 1.0 / 0.0999 ≈ 10.01
]


# Use default weights if none provided
if args.loss_weights is None:
    args.loss_weights = default_loss_weights
    print(f"Using intelligent default loss weights for RESCALED parameters: {args.loss_weights}")
    print("Normalization: weight = 1/rescaled_parameter_range to equalize relative errors")
    print("GNN_avg Rescaled ranges: turnover≈1.0, lambda1_rescaled≈3.0, lambda2_rescaled≈3.0, q01_rescaled≈0.3")
    print("Note: lambda1, lambda2, q01 are rescaled by norm_factor during graph preprocessing")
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

config = {
# Architecture
    'architecture': 'gnn_avg',
    'gcn_type': args.gcn_type,           # 'gcn' ou 'gin'
    'n_gcn': args.n_gcn,                 # Profondeur du graphe
    'hidden_size': args.hidden_size,
    'residual_connections': args.residual, # True/False        
    
    # Training / Optimization
    'optimizer': args.optimizer,
    'learning_rate': args.lr,
    'weight_decay': args.weight_decay,
    'batch_size': args.batch_size,
    'epochs': args.epochs,
    'patience': args.patience,

    # Scheduler (if you added one)
    'lr_scheduler': 'ReduceLROnPlateau',
    'lr_factor': args.lr_factor,
    'lr_patience': args.lr_patience,
    'loss_type': args.loss_type,
    'loss_weights': args.loss_weights,
}


wandb.init(
    project=args.wandb_project,
    name=args.wandb_run_name,
    config=config,
    mode="offline"
)

print("Loading GNN graph data from all files...")
encoding_path = args.data_dir

# Initialize lists to store all data
all_graph_data = []
all_param_data = []
total_samples = 0
target_samples = 100000
# Define column names for BiSSE parameters
column_names = ['index', 'lambda1', 'lambda2', 'turnover', 'sampling_frac', 'tree_size',
                'mu1', 'mu2', 'net_rate1', 'net_rate2', 'q01', 'q10', 
                'lambda2_ratio', 'q01_ratio']

# Rename columns using the function from the example
def rename_columns(df, names):
    df = df.rename(columns={i: names[i] for i in df.columns})
    return df

# Load data from all 11 files
for i in range(1, 12):  # Files 1 to 11
    print(f"Loading file {i}/11...")
    
    # Load parameters
    param_file = os.path.join(encoding_path, f"output_params{i}.txt")
    param_df_i = pd.read_csv(param_file, sep='\t', header=None, index_col=0)
    param_df_i = rename_columns(param_df_i, column_names)
    
    # Load graph data
    graph_file = os.path.join(encoding_path, "graph_state", f"graphs_data{i}.pkl")
    with open(graph_file, 'rb') as f:
        graph_data_i = pickle.load(f)
    # Align graphs and parameters

    rescale_file = os.path.join(encoding_path, "graph_state", f"rescale_factors_{i}.csv")
    rescale_factors_df = pd.read_csv(rescale_file)
    rescale_factors_i = rescale_factors_df.iloc[:, 0].values
    min_len = min(len(graph_data_i), len(param_df_i), len(rescale_factors_i))

    graph_data_i = graph_data_i[:min_len]
    param_df_i = param_df_i[:min_len]

    rescale_factors_i = rescale_factors_i[:min_len]
    
    # Add rescaling factor to parameter dataframe
    param_df_i['norm_factor'] = rescale_factors_i
    
    # Rescale target values according to scaling factor (lambda1, lambda2, q01 only)
    param_df_i['lambda1_rescaled'] = param_df_i['lambda1'] * param_df_i['norm_factor']
    param_df_i['lambda2_rescaled'] = param_df_i['lambda2'] * param_df_i['norm_factor'] 
    param_df_i['q01_rescaled'] = param_df_i['q01'] * param_df_i['norm_factor']
    
    # Calculate how many samples we need from this file
    remaining_samples = target_samples - total_samples
    samples_to_take = min(min_len, remaining_samples)
    
    # Take only the samples we need
    graph_data_i = graph_data_i[:samples_to_take]
    param_df_i = param_df_i[:samples_to_take]
    
    print(f"File {i}: {min_len} available, taking {samples_to_take} examples")
    
    all_graph_data.extend(graph_data_i)
    all_param_data.append(param_df_i)
    total_samples += samples_to_take
    
    print(f"  Total samples so far: {total_samples}/{target_samples}")
    
    # Stop if we've reached the target
    if total_samples >= target_samples:
        print(f"Reached target of {target_samples} samples after file {i}")
        break


# Concatenate all parameter data
param_df = pd.concat(all_param_data, ignore_index=True)
data_list = all_graph_data

print(f"Total examples loaded: {len(data_list)}")
print(f"Total parameter data shape: {param_df.shape}")
print(f"Final dataset: {len(data_list)} graphs and {param_df.shape} parameters")
# Targets
target_1 = "turnover"
target_2 = "lambda1_rescaled"
target_3 = "lambda2_rescaled"
target_4 = "q01_rescaled"

targets_df = param_df[[target_1, target_2, target_3, target_4]]
true = torch.tensor(targets_df.values).float()

def dict_to_pyg_data(graph_dict, target_tensor):
    """Convert optimized dictionary format to PyTorch Geometric Data object (FAST)"""
    x_all = torch.tensor(graph_dict['x'], dtype=torch.float32)
    indices_to_keep = [0, 1, 2, 3] 
    x_filtered = x_all[:, indices_to_keep]
    edge_index = torch.tensor(graph_dict['edge_index'], dtype=torch.long)
    
    y = target_tensor
    
    return Data(x=x_filtered, edge_index=edge_index, y=y)

pyg_data_list = []
for i, graph_dict in enumerate(tqdm(data_list, desc="Converting graphs")):
    pyg_data = dict_to_pyg_data(graph_dict, true[i])
    pyg_data_list.append(pyg_data)

data_list = pyg_data_list

n_total = len(data_list)
n_train = int(0.9 * n_total)  # 90% for training
n_valid = int(0.05 * n_total)  # 5% for validation
n_test = n_total - n_train - n_valid  # for testing


ind = np.arange(n_total)
np.random.shuffle(ind)

train_ind = ind[:n_train]
valid_ind = ind[n_train:n_train + n_valid]
test_ind = ind[n_train + n_valid:]

np.save(os.path.join(args.prediction_dir, "test_indices_bisse_avg.npy"), test_ind)
np.save(os.path.join(args.prediction_dir, "valid_indices_bisse_avg.npy"), valid_ind)
np.save(os.path.join(args.prediction_dir, "train_indices_bisse_avg.npy"), train_ind)

print(f"\nDivision des données:")
print(f"  - Entraînement: {len(train_ind)} graphes")
print(f"  - Validation: {len(valid_ind)} graphes")
print(f"  - Test: {len(test_ind)} graphes")

train_data = [data_list[i] for i in train_ind]
valid_data = [data_list[i] for i in valid_ind]
test_data = [data_list[i] for i in test_ind]
test_norm_factors = param_df.iloc[test_ind]['norm_factor'].values

# Converting the list to DataLoader
train_dl = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
valid_dl = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False)
test_dl = DataLoader(test_data, batch_size=1)


job_name = os.environ.get("SLURM_JOB_NAME", "default_run")
checkpoint_path = os.path.join(
    args.checkpoint_dir,
    f"{job_name}_best.pth"
)

# Define custom weighted loss
class WeightedL1Loss(nn.Module):
    def __init__(self, weights):
        super(WeightedL1Loss, self).__init__()
        self.weights = torch.tensor(weights, dtype=torch.float32)
    
    def forward(self, outputs, targets):
        if outputs.device != self.weights.device:
            self.weights = self.weights.to(outputs.device)
        losses = torch.abs(outputs - targets)
        weighted_losses = losses * self.weights
        return torch.mean(weighted_losses)


class GCN(torch.nn.Module):

    def __init__(self, n_in, n_out, n_hidden, n_conv_layers, gcn_type='gcn', residual=False, p_dropout=0.0):
        super().__init__()
        self.dropout = p_dropout
        self.gcn_type = gcn_type
        self.residual = residual

        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.projections = nn.ModuleList()

        # Build convolutional layers with expanding channel sizes
        current_in = n_in
        current_size = None
        for i in range(n_conv_layers):
            if i == 0:
                out_size = n_hidden
            elif i == 1:
                out_size = n_hidden
            else:
                out_size = current_size * 2

            # choose conv type
            if self.gcn_type == 'gcn':
                conv = GCNConv(current_in, out_size)
            elif self.gcn_type == 'gin':
                # GIN needs an internal MLP mapping current_in -> out_size
                nn_internal = nn.Sequential(
                    nn.Linear(current_in, out_size),
                    nn.ReLU(),
                    nn.Linear(out_size, out_size)
                )
                conv = GINConv(nn_internal, train_eps=True)

            self.conv_layers.append(conv)
            self.norms.append(nn.LayerNorm(out_size))

            # projection if residual and dims differ
            if self.residual:
                if current_in != out_size:
                    self.projections.append(nn.Linear(current_in, out_size))
                else:
                    # use identity placeholder
                    self.projections.append(nn.Identity())

            # update for next layer
            current_in = out_size
            current_size = out_size

        final_dim = current_size

        # Fully connected head
        self.fc1 = torch.nn.Linear(final_dim, n_hidden)
        self.fc2 = torch.nn.Linear(n_hidden, n_out)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Apply message passing layers with optional residuals
        for i, conv in enumerate(self.conv_layers):
            h = conv(x, edge_index)
            h = self.norms[i](h)
            h = F.relu(h)

            if self.residual:
                proj = self.projections[i]
                identity = proj(x) if not isinstance(proj, nn.Identity) else x
                x = h + identity
            else:
                x = h

            x = F.dropout(x, p=self.dropout, training=self.training)

        # Global pooling - average pooling
        x = global_mean_pool(x, batch)

        # Fully connected head
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        return x


# Model parameters
n_in = train_data[0].x.shape[1]  # Number of features
print(f"Number of input features: {n_in}")
n_out = 4  # Number of parameters to predict
n_hidden = args.hidden_size
n_conv_layers = args.n_gcn
p_dropout = args.dropout

model = GCN(n_in, n_out, n_hidden, n_conv_layers, gcn_type=args.gcn_type, residual=args.residual, p_dropout=p_dropout).to(device)
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of parameters in the model: {num_params}")
print(f"Model architecture: GNN with {num_params} parameters")
print(f"Architecture: {n_conv_layers} conv layers, hidden_size={args.hidden_size}, dropout={args.dropout}")

# Log model info to wandb
wandb.log({"model_parameters": num_params})

# Optimizer configuration
if args.optimizer == 'adam':
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
# Loss function configuration
if args.loss_type == 'weighted':
    criterion = WeightedL1Loss(args.loss_weights)
    print(f"Using weighted L1 loss with weights: {args.loss_weights}")
else:
    criterion = nn.L1Loss()
    print("Using standard L1 (MAE) loss")

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience, verbose=True)

# Checkpoint handling
start_epoch = 1
best_val_loss = float('inf')


if args.resume and os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    print(f"Resuming from epoch {start_epoch}, best val loss: {best_val_loss:.6f}")

# Evaluation only mode
if args.eval_only:
    if os.path.exists(checkpoint_path):
        print(f"Loading model for evaluation from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint.get('val_loss', 'N/A')}")
    else:
        print("❌ No checkpoint found for evaluation!")
        sys.exit(1)
        
    # Evaluation sur le test set
    model.eval()
    pred = [[] for _ in range(n_out)]
    true_list = [[] for _ in range(n_out)]

    with torch.no_grad():
        for batch in tqdm(test_dl, desc="Evaluation"):
            batch = batch.to(device)
            outputs = model(batch)
            p = outputs.cpu().numpy().reshape(-1, n_out)
            t = batch.y.cpu().numpy().reshape(-1, n_out)
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_list[i].extend(t[:, i])

    # Calculate the metrics
    pred_np = np.array(pred)
    true_vals = np.array(true_list)  # Convert to a NumPy array to simplify calculations

    # Parameter names for clear display
    target_names = ["turnover", "lambda1", "lambda2", "q01"]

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

    file_path = os.path.join(pred_dir, f"pred_bisse_GNN_avg_test_{job_name}.npy")
    np.save(file_path, pred_np)

    np.save(os.path.join(pred_dir, "true_GNN_avg_test.npy"), true_vals)

    print(f"Predictions saved: {os.path.basename(file_path)}")
    print("Reference values saved: true_GNN_avg_test.npy")

    wandb.finish()
    print("GNN Average training and evaluation completed successfully!")
    sys.exit(0)

# Training functions
def train_batch(batch):
    optimizer.zero_grad()
    batch = batch.to(device)
    outputs = model(batch)
    targets = batch.y.to(outputs.device)
    targets = targets.view(outputs.shape)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
    return loss.item()


def valid_batch(batch):
    batch = batch.to(device)
    outputs = model(batch)
    targets = batch.y.to(outputs.device)
    targets = targets.view(outputs.shape)
    loss = criterion(outputs, targets)
    return loss.item()

# Training loop
if not args.eval_only:
    epoch = start_epoch
    trigger = 0
    last_loss = best_val_loss
    train_losses = []
    valid_losses = []

    print(f"Starting training from epoch {epoch}")
n_epochs = args.epochs
patience = args.patience
while epoch < n_epochs and trigger < patience:
    model.train()
    train_loss = []
    for batch in tqdm(train_dl, desc=f"Epoch {epoch} - Train"):
        loss = train_batch(batch)
        train_loss.append(loss)
    
    epoch_train_loss = np.mean(train_loss)
    print(f"epoch {epoch}/{n_epochs} - train - loss: {epoch_train_loss}")
    train_losses.append(epoch_train_loss)

    model.eval()
    valid_loss = []
    with torch.no_grad():
        for batch in tqdm(valid_dl, desc=f"Epoch {epoch} - Valid"):
            loss = valid_batch(batch)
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
        current_lr = optimizer.param_groups[0]['lr']
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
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


plt.figure(figsize=(10, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss')
plt.plot(range(1, len(valid_losses) + 1), valid_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.yscale('log')
plt.title('Training and Validation Loss (Log Scale)')
plt.legend()

# Also send to wandb
wandb.log({"training_curves": wandb.Image(plt)})
plt.close()



# Load the best model for evaluation
if os.path.exists(checkpoint_path):
    print(f"Loading best model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.6f}")
plt.legend()
plt.grid(True, alpha=0.3)

# Also send to wandb
wandb.log({"training_curves": wandb.Image(plt)})
plt.close()

# Load the best model for evaluation
if os.path.exists(checkpoint_path):
    print(f"Loading best model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded - epoch {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.6f}")

# Evaluation sur le test set  
print("\n" + "="*60)
print("                ÉVALUATION DU MODÈLE GNN_AVG")
print("="*60)

n_out = 4  # Number of output parameters

model.eval()
pred = [[] for _ in range(n_out)]
true_list = [[] for _ in range(n_out)]
with torch.no_grad():
    for batch in tqdm(test_dl, desc="Test evaluation"):
        batch = batch.to(device)
        output = model(batch)
        p = output.cpu().numpy().reshape(-1, n_out)
        t = batch.y.cpu().numpy().reshape(-1, n_out)
        for i in range(n_out):
            pred[i].extend(p[:, i])
            true_list[i].extend(t[:, i])

# Convert to numpy arrays for easier manipulation
pred_np = np.array(pred)
true_vals = np.array(true_list)

# IMPORTANT: Rescale the predictions back to the original parameter values
print("Dé-rescaling des prédictions vers les vrais paramètres...")

# To undo rescaling, we need the normalization factors for each validation tree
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

print(f"\nNombre d'arbres testés: {len(pred[0])}")
print(f"Paramètres évalués: {', '.join(target_names)} (vrais paramètres)")

# Calculate MAE for each parameter
print("\n" + "-"*60)
print("           ERREUR ABSOLUE MOYENNE (MAE) PAR PARAMÈTRE")
print("-"*60)
mae_values = []
for i in range(n_out):
    mae = np.mean(np.abs(np.array(pred_np[i]) - np.array(true_vals[i])))
    mae_values.append(mae)
    print(f"{target_descriptions[i]:40} | MAE: {mae:.6f}")

# Calculate mu1 and mu2 from the unscaled predictions and true values (up front)
pred_mu1 = pred_np[1] * pred_np[0]  # lambda1 * turnover
pred_mu2 = pred_np[2] * pred_np[0]  # lambda2 * turnover

true_mu1 = true_vals[1] * true_vals[0]  # True mu1 values
true_mu2 = true_vals[2] * true_vals[0]  # True mu2 values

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
file_path = os.path.join(pred_dir, f"pred_bisse_GNN_avg_{job_name}.npy")
true_path = os.path.join(pred_dir, "true_GNN_avg.npy")
np.save(file_path, pred_np)
np.save(true_path, true_vals)

print(f"Predictions saved: {os.path.basename(file_path)}")
print(f"Reference values saved: {os.path.basename(true_path)}")

# Finalize wandb run
wandb.finish()
print("GNN Average training and evaluation completed successfully!")
