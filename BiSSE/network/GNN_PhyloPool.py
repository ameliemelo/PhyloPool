import torch
from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GINConv
import torch_geometric
from torch_geometric.utils import to_dense_batch
import pickle
import numpy as np
import pandas as pd
from torch_scatter import scatter_mean
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
import time
import os
os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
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
torch_geometric.seed_everything(113)

# torch.use_deterministic_algorithms(False)

# torch.set_float32_matmul_precision('high')
# Jean Zay configuration
def parse_args():
    parser = argparse.ArgumentParser(description='GNN PhyloPool training for BiSSE')
    parser.add_argument('--wandb-project', default='gnn-pp-ratio-sampling-NOscheduler', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name (auto-generated if None)')
    parser.add_argument('--checkpoint-dir', default='checkpoints/gnn_pp_ratio_sampling', help='Directory to save checkpoints')
    parser.add_argument('--data-dir', default='creation_bisse/big', help='Directory containing graph encodings and parameters')
    parser.add_argument('--prediction-dir', default='prediction/gnn_pp_ratio_sampling', help='Directory to save predictions and split indices')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', '--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='Weight decay for optimizer')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'adamw', 'sgd'], help='Optimizer type')
    parser.add_argument('--lr-scheduler', action='store_true', help='Use LR scheduler')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='Factor to reduce LR')
    parser.add_argument('--lr-patience', type=int, default=3, help='Patience for LR scheduler')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu, auto-detect if None)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate on the test set and exit')
    parser.add_argument('--residual', action='store_true', help='Use residual connections in GNN layers')
    
    # Architecture hyperparameters  
    parser.add_argument('--hidden-size', type=int, default=128, help='Hidden layer size')
    parser.add_argument('--n-gcn', type=int, default=3, help='Number of graph convolution layers')
    parser.add_argument('--gcn-type', default='gcn', choices=['gcn', 'gin'], help='Type of graph convolution layer')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')
    parser.add_argument('--ker-size', type=int, default=5, help='Kernel size for 1D convolutions in PhyloPool')
    
    # Loss function configuration
    parser.add_argument('--loss-type', default='mae', choices=['mae', 'weighted'], help='Type of loss function')
    parser.add_argument('--loss-weights', nargs=4, type=float, default=None, 
                        help='Weights for each parameter in weighted loss [turnover, lambda1, lambda2, q01]. If None, uses intelligent defaults based on parameter ranges')
    
    return parser.parse_args()

args = parse_args()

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

# Wandb configuration
config = {
# Architecture
    'architecture': 'gnn_pp_ratio_sampling',
    'gcn_type': args.gcn_type,           # 'gcn' ou 'gin'
    'n_gcn': args.n_gcn,                 # Profondeur du graphe
    'hidden_size': args.hidden_size,
    'residual_connections': args.residual, # True/False
    'ker_size': args.ker_size,           # Taille du noyau Conv1D
    'dropout': args.dropout,
    
    # Training / Optimization
    'optimizer': args.optimizer,
    'learning_rate': args.lr,
    'weight_decay': args.weight_decay,
    'batch_size': args.batch_size,
    'epochs': args.epochs,

    # Scheduler (if you added one)
    'lr_scheduler': 'ReduceLROnPlateau',
    'lr_factor': args.lr_factor,
    'lr_patience': args.lr_patience,
    'loss_type': args.loss_type,
    'loss_weights': args.loss_weights,
}

# Initialiser wandb
wandb.init(
    project=args.wandb_project, 
    name=args.wandb_run_name,
    config=config,
    mode="offline"  # For Jean Zay
)

# Save the wandb configuration with the checkpoints
wandb_config = wandb.config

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
    rescale_factors_i = rescale_factors_df.iloc[:, 0].values  # First (and only) column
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
data_list = all_graph_data  # For compatibility with the rest of the code

print(f"Total examples loaded: {len(data_list)}")
print(f"Total parameter data shape: {param_df.shape}")
print(f"Final dataset: {len(data_list)} graphs and {param_df.shape} parameters")
# Show first few parameter values
# Targets
target_1 = "turnover"
target_2 = "lambda1_rescaled"  # RESCALED version
target_3 = "lambda2_rescaled"  # RESCALED version
target_4 = "q01_rescaled"      # RESCALED version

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

print(f"Conversion terminée! {len(data_list)} graphes convertis.")

n_total = len(data_list)
n_train = int(0.9 * n_total)  # 90% for training
n_valid = int(0.05 * n_total)  # 5% for validation
n_test = n_total - n_train - n_valid  # for testing

ind = np.arange(n_total)
np.random.shuffle(ind)

train_ind = ind[:n_train]
valid_ind = ind[n_train:n_train + n_valid]
test_ind = ind[n_train + n_valid:]
os.makedirs(args.prediction_dir, exist_ok=True)
np.save(os.path.join(args.prediction_dir, "gnn_pp_ratio_sampling_test.npy"), test_ind)
np.save(os.path.join(args.prediction_dir, "gnn_pp_ratio_sampling_valid.npy"), valid_ind)
np.save(os.path.join(args.prediction_dir, "gnn_pp_ratio_sampling_train.npy"), train_ind)


print(f"\nDivision des données:")
print(f"  - Entraînement: {len(train_ind)} graphes")
print(f"  - Validation: {len(valid_ind)} graphes")
print(f"  - Test: {len(test_ind)} graphes")

# Splitting the dataset between training, validation and test
train_data = [data_list[i] for i in train_ind]
valid_data = [data_list[i] for i in valid_ind]
test_data = [data_list[i] for i in test_ind]

# Converting the list to DataLoader
train_dl = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
valid_dl = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False)
test_dl = DataLoader(test_data, batch_size=1)

print("DataLoaders créés avec succès!")

job_name = os.environ.get("SLURM_JOB_NAME", "default_run")
checkpoint_path = os.path.join(
    args.checkpoint_dir,
    f"{job_name}_best.pth"
)

eval_only_mode = False
if args.eval_only:
    eval_only_mode = True

# Define custom weighted loss
class WeightedL1Loss(nn.Module):
    def __init__(self, weights):
        super(WeightedL1Loss, self).__init__()
        self.weights = torch.tensor(weights, dtype=torch.float32)
    
    def forward(self, outputs, targets):
        if outputs.device != self.weights.device:
            self.weights = self.weights.to(outputs.device)
        targets = targets.view(outputs.shape)
        losses = torch.abs(outputs - targets)
        weighted_losses = losses * self.weights
        return torch.mean(weighted_losses)

# Define the loss function
if args.loss_type == 'mae':
    loss_fn = nn.L1Loss()
    print("Using MAE (L1) loss function")
elif args.loss_type == 'weighted':
    loss_fn = WeightedL1Loss(args.loss_weights)
    print(f"Using WeightedL1Loss with weights: {args.loss_weights}")
else:
    raise ValueError(f"Unknown loss type: {args.loss_type}")


class GNN_fast(torch.nn.Module):
    def __init__(self, n_in, n_out, n_hidden, n_gcn, p_dropout, ker_size, gcn_type='gcn', residual=False):
        super(GNN_fast, self).__init__()

        self.gcn_type = gcn_type
        self.residual = residual
        self.n_parts = 10
        self.ker_size = ker_size
        self.p_dropout = p_dropout

        # Message Passing Layers
        self.message_passing_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # Project the residual if the dimensions differ
        if self.residual and n_in != n_hidden:
            self.lin_proj = nn.Linear(n_in, n_hidden)
        else:
            self.lin_proj = None

        for i in range(n_gcn):
            # The first layer takes n_in; subsequent layers take n_hidden
            in_channels = n_in if i == 0 else n_hidden
            
            if self.gcn_type == 'gin':
                # GIN requires an internal MLP
                nn_internal = nn.Sequential(
                    nn.Linear(in_channels, n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden)
                )
                self.message_passing_layers.append(GINConv(nn_internal, train_eps=True))
            elif self.gcn_type == 'gcn':
                self.message_passing_layers.append(GCNConv(in_channels, n_hidden))
            
            self.norms.append(nn.LayerNorm(n_hidden))
        self.n_parts = 10
        
        self.conv1 = nn.Conv1d(n_hidden, 2*n_hidden, kernel_size=ker_size, padding=ker_size//2)
        self.conv2 = nn.Conv1d(2*n_hidden, 4*n_hidden, kernel_size=ker_size, padding=ker_size//2)
        self.conv3 = nn.Conv1d(4*n_hidden, 8*n_hidden, kernel_size=ker_size, padding=ker_size//2)

        self.fc1 = nn.Linear(in_features=8*n_hidden*self.n_parts, out_features=100)
        self.fc2 = nn.Linear(100, n_out)
        self.dropout = nn.Dropout(p=p_dropout)


    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        if self.residual:
            identity = self.lin_proj(x) if self.lin_proj is not None else x

        # --- Partie GNN ---
        for i, (conv, norm) in enumerate(zip(self.message_passing_layers, self.norms)):
            h = conv(x, edge_index)
            h = norm(h)
            h = F.relu(h)
            
            if self.residual:
                x = h + identity
                identity = x # For the next layer
            else:
                x = h

        x_dense, _ = to_dense_batch(x, batch, max_num_nodes=1000)
        x_padded = x_dense.permute(0, 2, 1)

        x_padded = F.avg_pool1d(F.relu(self.conv1(x_padded)), kernel_size=2)
        x_padded = F.avg_pool1d(F.relu(self.conv2(x_padded)), kernel_size=2)
        x_padded = F.avg_pool1d(F.relu(self.conv3(x_padded)), kernel_size=2)

        # Calculate the valid nodes for each graph (without padding)

        B, C, N_effective = x_padded.shape
        valid_counts = data.ptr[1:] - data.ptr[:-1] # Initial node count per tree
        valid_counts = valid_counts // 8


        node_indices = torch.arange(N_effective, device=x_padded.device).unsqueeze(0).expand(B, -1)

        # Create a mask to keep only nodes < valid_counts
        valid_mask = node_indices < valid_counts.unsqueeze(1)

        segment_ids = (node_indices.float() * self.n_parts / valid_counts.unsqueeze(1).float()).long()
        segment_ids = segment_ids.clamp(max=self.n_parts - 1)

        batch_offsets = torch.arange(B, device=x_padded.device) * self.n_parts
        global_segment_ids = segment_ids + batch_offsets.unsqueeze(1)


        x_flat = x_padded.permute(0, 2, 1).reshape(-1, C)
        flat_segment_ids = global_segment_ids.reshape(-1)
        flat_valid_mask = valid_mask.reshape(-1)

        pool_out = scatter_mean(x_flat[flat_valid_mask], 
                                flat_segment_ids[flat_valid_mask], 
                                dim=0, 
                                dim_size=B * self.n_parts)


        out = pool_out.view(B, self.n_parts * C)
        out = self.dropout(F.relu(self.fc1(out)))
        out = self.fc2(out)
        return out
        
        

# Model parameters exactly like GNN_avg.py
n_in = train_data[0].x.shape[1]  # Number of features
print(f"Number of input features per node: {n_in}")
n_out = 4  # Number of parameters to predict
n_hidden = args.hidden_size
n_gcn = args.n_gcn
gcn_type = args.gcn_type
residual = args.residual
p_dropout = args.dropout
ker_size = args.ker_size

model = GNN_fast(n_in, n_out, n_hidden, n_gcn, p_dropout, ker_size, gcn_type=gcn_type, residual=residual).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience, verbose=True)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of parameters in the model: {num_params}")
print(f"Model architecture: GNN_phylopool with {num_params} parameters")
print(f"Architecture: {n_gcn} conv layers, hidden_size={args.hidden_size}, dropout={args.dropout}")

# Log model info to wandb
wandb.log({"model_parameters": num_params})




print(f"\n🏗️  ARCHITECTURE DU MODÈLE GNN_phylopool:")
print(f"  - Dimension d'entrée (features par nœud): {n_in}")
print(f"  - Nombre de paramètres de sortie: {n_out}")
print(f"  - Taille cachée: {args.hidden_size}")
print(f"  - Nombre de couches conv graph: {args.n_gcn}")
print(f"  - Dropout: {args.dropout}")
print(f"  - Kernel size conv1d: {args.ker_size}")

# Defining training and validation functions 
def train(model, data):
    optimizer.zero_grad()
    out = model(data)
    batch_size = data.batch.max().item() + 1  # number of trees in the batch 
    target = data.y.reshape([batch_size, n_out])
    loss = loss_fn(out, target)
    loss.backward() 
    optimizer.step()
    return loss

def valid(model, data):
    out = model(data)
    batch_size = data.batch.max().item() + 1  # number of trees in the batch 
    target = data.y.reshape([batch_size, n_out])
    loss = loss_fn(out, target)
    return loss
# If eval-only was requested, load checkpoint, evaluate on test_dl, save preds/true and exit
if eval_only_mode:
    if os.path.exists(checkpoint_path):
        print(f"📂 Chargement du checkpoint pour évaluation: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Checkpoint chargé: epoch {checkpoint.get('epoch','?')}, valid_loss: {checkpoint.get('valid_loss',0):.6f}")
    else:
        print(f"❌ Aucun checkpoint trouvé dans {checkpoint_path}")
        sys.exit(1)

    # Evaluate on the test set (test_dl) and save predictions + true values
    model.eval()
    n_out = 4
    pred = [[] for _ in range(n_out)]
    true_list = [[] for _ in range(n_out)]
    with torch.no_grad():
        for batch in tqdm(test_dl, desc="Évaluation test Set"):
            batch = batch.to(device)
            output = model(batch)
            p = output.cpu().numpy().reshape(-1, n_out)
            t = batch.y.cpu().numpy().reshape(-1, n_out)
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_list[i].extend(t[:, i])

    pred_np = np.array(pred)
    true_vals = np.array(true_list)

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

    # Save into the common prediction/test folder (like GNN_avg.py)
    pred_dir = os.path.join(args.prediction_dir, "test")
    os.makedirs(pred_dir, exist_ok=True)
    file_path = os.path.join(pred_dir, f"pred_bisse_GNN_pp_ratio_sampling_test_{job_name}.npy")
    np.save(file_path, pred_np)
    np.save(os.path.join(pred_dir, "true_GNN_pp_ratio_sampling_test.npy"), true_vals)
    print(f"Predictions saved: {os.path.basename(file_path)}")
    print("Reference values saved: true_GNN_pp_ratio_sampling_test.npy")
    wandb.finish()
    sys.exit(0)

# Training loop
epoch = 1
trigger = 0
last_loss = 1000
train_losses = []
valid_losses = []

# Checkpoint resumption logic (like GNN_avg.py)
if args.resume:
    if os.path.exists(checkpoint_path):
        print(f"📂 Reprise depuis le checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch'] + 1
        last_loss = checkpoint['valid_loss']
        print(f"✅ Checkpoint chargé: epoch {checkpoint['epoch']}, valid_loss: {last_loss:.6f}")
        print(f"🔄 Reprise de l'entraînement à l'epoch {epoch}")
    else:
        print(f"❌ Pas de checkpoint trouvé dans {checkpoint_path}, début depuis zéro")
else:
    print("🆕 Début d'un nouvel entraînement")

print(f"\nDébut de l'entraînement du GCN...")
print(f"Modèle: {n_in} features → {args.hidden_size} hidden → {n_out} outputs")

while epoch <= args.epochs and trigger < args.patience:
    # Training
    start_time = time.time()
    model.train()
    train_loss = []
    for data in tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs} - Train"):
        data = data.to(device)
        loss = train(model, data)
        train_loss.append(loss.item())
    
    avg_train_loss = np.mean(train_loss)
    train_losses.append(avg_train_loss)
    print(f"Epoch {epoch}/{args.epochs} - Train Loss: {avg_train_loss:.6f}")

    # Validation
    model.eval()
    valid_loss = []
    with torch.no_grad():
        for data in tqdm(valid_dl, desc=f"Epoch {epoch}/{args.epochs} - Valid"):
            data = data.to(device)
            loss = valid(model, data)
            valid_loss.append(loss.item())
    
    avg_valid_loss = np.mean(valid_loss)
    valid_losses.append(avg_valid_loss)
    epoch_duration = time.time() - start_time

    scheduler.step(avg_valid_loss)

    print(f"⏱️ Epoch {epoch} terminée en {epoch_duration:.2f}s "
          f"| Train: {avg_train_loss:.6f} | Valid: {avg_valid_loss:.6f}")

    # Early stopping and checkpoint management  
    if avg_valid_loss > last_loss:
        trigger += 1
    else:
        trigger = 0
        last_loss = avg_valid_loss
        
        # Save best model checkpoint (like GNN_avg.py)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        current_lr = optimizer.param_groups[0]['lr']
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'valid_loss': avg_valid_loss,
            'args': args,
            'config': config,
            'learning_rate': current_lr,
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None

        }
        torch.save(checkpoint, checkpoint_path)
        print(f"✅ Meilleur modèle sauvé à l'epoch {epoch} (valid_loss: {avg_valid_loss:.6f})")

    # Log to wandb
    wandb.log({
        'epoch': epoch,
        'train_loss': avg_train_loss, 
        'valid_loss': avg_valid_loss,
        'trigger': trigger,
        'learning_rate': current_lr
    })

    epoch += 1

print(f"Entraînement terminé après {epoch-1} epochs")

# Plot training curves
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




# Evaluation like CNN_ltt.py with modern metrics
print("\n" + "="*60)
print("                ÉVALUATION DU MODÈLE GNN_PHYLOPOOL")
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

pred_np = np.array(pred)
true_vals = np.array(true_list)  # Convert to a NumPy array to simplify calculations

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
    mae = np.mean(np.abs(np.array(pred_np[i]) - np.array(true_vals[i])))
    mae_values.append(mae)
    print(f"{target_descriptions[i]:40} | MAE: {mae:.6f}")

pred_mu1 = pred_np[1] * pred_np[0]  # lambda1 * turnover
pred_mu2 = pred_np[2] * pred_np[0]  # lambda2 * turnover

true_mu1 = true_vals[1] * true_vals[0]  # True mu1 values
true_mu2 = true_vals[2] * true_vals[0]  # vr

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
file_path = os.path.join(pred_dir, f"pred_gnn_pp_ratio_sampling_{job_name}.npy")
true_path = os.path.join(pred_dir, "true_gnn_pp_ratio_sampling.npy")
np.save(file_path, pred_np)
np.save(true_path, true_vals)

print(f"Predictions saved: {os.path.basename(file_path)}")
print(f"Reference values saved: {os.path.basename(true_path)}")
wandb.finish()
