import sys
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

import os

import rpy2.robjects as robjects


from rpy2.robjects import pandas2ri # load R object 
import pandas as pd
from tqdm import tqdm 
import matplotlib.pyplot as plt 
import numpy as np
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import rpy2.robjects as robjects # load R object 
from rpy2.robjects import pandas2ri # load R object 
from tqdm import tqdm 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import StandardScaler
import argparse

torch.manual_seed(113)
np.random.seed(113)


def parse_args():
    parser = argparse.ArgumentParser(description='MLP Summary Statistics training for CRBD')
    parser.add_argument('--wandb-project', default='crbd-mlp-ss', help='Wandb project name')
    parser.add_argument('--wandb-run-name', default=None, help='Wandb run name')
    parser.add_argument('--checkpoint-dir', default='checkpoints/CRBD_MLP_ss', help='Directory to save checkpoints')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--lr', '--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden-size', type=int, default=100, help='Hidden layer size')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout probability')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu)')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate on the test set and stop')
    return parser.parse_args()


args = parse_args()

# Device
if args.device is None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device(args.device)

print(f"Using device: {device}")

# Ensure checkpoint dir
os.makedirs(args.checkpoint_dir, exist_ok=True)

# Wandb config
config = {
    'batch_size': args.batch_size,
    'learning_rate': args.lr,
    'epochs': args.epochs,
    'patience': args.patience,
    'hidden_size': args.hidden_size,
    'dropout': args.dropout,
    'device': str(device),
    'model': 'MLP_SS',
    'dataset': 'CRBD_summary_stats'
}


def scale_summary_statistics(df, n_taxa):
    # Identify columns to scale
    col_ltt_t = [col for col in df.columns if col.startswith("ltt_t")]
    col_ltt_n = [col for col in df.columns if col.startswith("ltt_N")]
    col_ss = [col for col in df.columns if col not in col_ltt_t + col_ltt_n ]

    # Scale ltt_t and ltt_N columns
    # Protect against zero min
    for col in col_ltt_t:
        minv = df[col].min()
        if minv == 0:
            minv = 1.0
        df[col] = df[col] / abs(minv)
    for col in col_ltt_n:
        df[col] = df[col] / n_taxa

    # Scale remaining columns with StandardScaler
    if len(col_ss) > 0:
        df[col_ss] = df[col_ss] / df[col_ss].std()

    return df


# --- Data loading (CRBD specific) ---
pandas2ri.activate()

fname_sumstat = "/data/sumstat-100k-crbd.rds"
fname_param = "/data/true-parameters-100k-crbd.rds"

readRDS = robjects.r['readRDS']
print(f"Loading CRBD summary statistics from {fname_sumstat}")

df_sumstat = readRDS(fname_sumstat)
df_sumstat = pandas2ri.rpy2py(df_sumstat)

# remove potential parameter columns at the end (keeps only features)
df_sumstat = df_sumstat.iloc[:, :-2]

df_chain = pd.read_csv("/data/crbd_chains.csv")
df_sumstat = pd.concat([df_sumstat.reset_index(drop=True),
                        df_chain.reset_index(drop=True)], axis=1) 
assert len(df_sumstat) == len(df_chain)

print(set(type(c) for c in df_sumstat.columns))
print("colums names:", list(df_sumstat.columns))

df_sumstat.columns = [str(c) for c in df_sumstat.columns]

print(f"Summary statistics dataframe shape after loading and concatenation: {df_sumstat.shape}")
df_sumstat = scale_summary_statistics(df_sumstat, 1000)
n_trees = len(df_sumstat)

print(f"Loaded summary statistics dataframe with shape: {df_sumstat.shape}")
print("First few rows of summary statistics:")
print("Columns in summary statistics:", list(df_sumstat.columns))

print(f"Loading CRBD true parameters from {fname_param}")
df_param = readRDS(fname_param)
true = pandas2ri.rpy2py(df_param)
with (robjects.default_converter + pandas2ri.converter).context():
    true = robjects.conversion.get_conversion().rpy2py(true)

# Train/valid/test split
ind = np.arange(0, n_trees)

np.random.shuffle(ind)

n_train = min(90000, int(0.9 * n_trees))
n_valid = min(5000, int(0.05 * n_trees))
n_test = n_trees - n_train - n_valid

train_ind = ind[0:n_train]
valid_ind = ind[n_train:n_train + n_valid]
test_ind = ind[n_train + n_valid:]

os.makedirs('indices', exist_ok=True)
np.save('indices/test_indices_crbd_mlp.npy', test_ind)
np.save('indices/valid_indices_crbd_mlp.npy', valid_ind)
np.save('indices/train_indices_crbd_mlp.npy', train_ind)



print(f"Train/valid/test sizes: {len(train_ind)}, {len(valid_ind)}, {len(test_ind)}")

# Build tensors
device_str = device
train_inputs = torch.tensor(df_sumstat.iloc[train_ind].values).float().to(device_str)
valid_inputs = torch.tensor(df_sumstat.iloc[valid_ind].values).float().to(device_str)
test_inputs = torch.tensor(df_sumstat.iloc[test_ind].values).float().to(device_str)

train_targets = torch.tensor([[true['lambda'][i], true['mu'][i]] for i in train_ind]).float().to(device_str)
valid_targets = torch.tensor([[true['lambda'][i], true['mu'][i]] for i in valid_ind]).float().to(device_str)
test_targets = torch.tensor([[true['lambda'][i], true['mu'][i]] for i in test_ind]).float().to(device_str)

train_dataset = TensorDataset(train_inputs, train_targets)
valid_dataset = TensorDataset(valid_inputs, valid_targets)
test_dataset = TensorDataset(test_inputs, test_targets)

train_dl = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
valid_dl = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Model
n_in = df_sumstat.shape[1]
print(f"Number of input features: {n_in}")
n_out = 2
n_hidden = args.hidden_size
p_dropout = args.dropout

class SS_DNN(nn.Module):
    def __init__(self, n_in, n_out, n_hidden, p_dropout, n_layers=5):
        super(SS_DNN, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(n_in, n_hidden))
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_hidden, n_hidden))
        self.output_layer = nn.Linear(n_hidden, n_out)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p_dropout)
        self.n_layers = n_layers

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = self.relu(x)
            if i < self.n_layers - 1:
                x = self.dropout(x)
        x = self.output_layer(x)
        return x


dnn = SS_DNN(n_in, n_out, n_hidden, p_dropout).to(device_str)
num_params = sum(p.numel() for p in dnn.parameters() if p.requires_grad)
print(f"Number of parameters in the model : {num_params}")


learning_rate = args.lr
betas = (0.9, 0.999)
eps = 1e-08
weight_decay = 0
amsgrad = False
# Optimizer and loss
opt = optim.Adam(dnn.parameters(), lr=learning_rate, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
loss_fn = nn.L1Loss()

# Training utilities
def train_epoch():
    dnn.train()
    losses = []
    for inputs, targets in train_dl:
        inputs, targets = inputs.to(device_str), targets.to(device_str)
        opt.zero_grad()
        outputs = dnn(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return np.mean(losses)

def eval_epoch(loader):
    dnn.eval()
    losses = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device_str), targets.to(device_str)
            outputs = dnn(inputs)
            loss = loss_fn(outputs, targets)
            losses.append(loss.item())
    return np.mean(losses)

# Optionally resume
best_loss = float('inf')
start_epoch = 1

if args.resume:
    ckpt_path = os.path.join(args.checkpoint_dir, 'CRBD_MLP_14ss_checkpoint.pth')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device_str)
        dnn.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        best_loss = ckpt.get('best_loss', best_loss)
        start_epoch = ckpt.get('epoch', 1) + 1
        print(f"Resumed from checkpoint {ckpt_path}, starting at epoch {start_epoch}")

check = True
if check:
    # Evaluate and exit
    # Load best checkpoint if available, then evaluate
    ckpt_path = os.path.join(args.checkpoint_dir, 'CRBD_MLP_14ss_checkpoint.pth')
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path} for eval-only mode")
        checkpoint = torch.load(ckpt_path, map_location=device_str)
        dnn.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"No checkpoint found at {ckpt_path} for eval-only; aborting")
        sys.exit(1)
    dnn.eval()
    pred = [[] for _ in range(n_out)]
    true_list = [[] for _ in range(n_out)]
    start_time = time.time()
    with torch.no_grad():
        for inputs, targets in tqdm(test_dl):
            inputs, targets = inputs.to(device_str), targets.to(device_str)
            output = dnn(inputs)
            p = output.detach().cpu().numpy()
            for i in range(n_out):
                pred[i].extend(p[:, i])
                true_list[i].extend(targets.detach().cpu().numpy()[:, i])
    end_time = time.time()
    np.save("pred_test_crbd_MLP_14ss.npy", np.array(pred))
    np.save("true_test_crbd_MLP_14ss.npy", np.array(true_list))
    print('Evaluation finished (eval-only)')
    sys.exit(0)

# Training loop with early stopping
patience = args.patience
trigger = 0
train_losses = []
valid_losses = []
for epoch in range(start_epoch, args.epochs + 1):
    train_loss = train_epoch()
    valid_loss = eval_epoch(valid_dl)
    print(f"epoch {epoch}/{args.epochs} - train loss: {train_loss:.6f} - valid loss: {valid_loss:.6f}")
    # collect losses for plotting later
    train_losses.append(train_loss)
    valid_losses.append(valid_loss)

    # Checkpoint on improvement
    if valid_loss < best_loss:
        best_loss = valid_loss
        trigger = 0
        ckpt = {
            'epoch': epoch,
            'model_state_dict': dnn.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'best_loss': best_loss
        }
        ckpt_path = os.path.join(args.checkpoint_dir, 'CRBD_MLP_14ss_checkpoint.pth')
        torch.save(ckpt, ckpt_path)
        print(f"Saved improved checkpoint to {ckpt_path} (valid loss {valid_loss:.6f})")
    else:
        trigger += 1

    if trigger >= patience:
        print(f"Early stopping after {epoch} epochs (no improvement for {patience} epochs)")
        break


# Load best checkpoint (if any) before final evaluation so we evaluate the best validation model
ckpt_path = os.path.join(args.checkpoint_dir, 'CRBD_MLP_14ss_checkpoint.pth')
if os.path.exists(ckpt_path):
    try:
        print(f"Loading best model from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device_str)
        dnn.load_state_dict(checkpoint['model_state_dict'])
        print(f"Best model loaded - epoch {checkpoint.get('epoch','N/A')}, best_val_loss: {checkpoint.get('best_loss', checkpoint.get('val_loss','N/A'))}")
    except Exception as e:
        print(f"Could not load checkpoint {ckpt_path}: {e}")
else:
    print(f"No checkpoint found at {ckpt_path}; evaluating current model weights.")

# Final evaluation on test set
dnn.eval()
pred = [[] for _ in range(n_out)]
true_list = [[] for _ in range(n_out)]
with torch.no_grad():
    for inputs, targets in tqdm(test_dl):
        inputs, targets = inputs.to(device_str), targets.to(device_str)
        output = dnn(inputs)
        p = output.cpu().numpy()
        for i in range(n_out):
            pred[i].extend(p[:, i])
            true_list[i].extend(targets.detach().cpu().numpy()[:, i])

np.save(os.path.join(args.checkpoint_dir, 'pred_crbd_MLP_14ss.npy'), np.array(pred))

