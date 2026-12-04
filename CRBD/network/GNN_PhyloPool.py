import sys
from matplotlib import pyplot as plt
import torch
import time
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv
from torch_geometric.utils import to_dense_batch
import torch_geometric
# import rpy2.robjects as robjects # load R object 
# from rpy2.robjects import pandas2ri # load R object 
from tqdm import tqdm # print progress bar 
import pickle # save object 
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from torch_scatter import scatter_add, scatter_mean
import time
import os
import random

random.seed(113)
np.random.seed(113)
torch.manual_seed(113)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(113) 
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch_geometric.seed_everything(113)

torch.use_deterministic_algorithms(True)

# Global parameters
load_data =True# if data is already saved on the good format, else False
device = "cuda" if torch.cuda.is_available() else "cpu"  # Use GPU if available
print("Using device:", device)
batch_size_max = 64 # max. number of trees per batch 
n_train = 90000 # size of training set 
n_valid = 5000 # size of validation set 
n_test  = 5000

# If you have created your own dataset from the github use this code

# pandas2ri.activate()
# fname_graph = "data/graph-100k-crbd.rds"
# fname_param = "true-parameters-100k-crbd.rds"
# readRDS = robjects.r['readRDS']
# df_graph = readRDS(fname_graph)
# df_graph = pandas2ri.rpy2py(df_graph) # data.frame containing tree information

# df_param = readRDS(fname_param)
# df_param = pandas2ri.rpy2py(df_param) # data.frame containing target parameters

# n_param = len(df_param) # number of parameters to guess for each tree 
# n_trees =len(df_graph) # total number of trees of the dataset 


# # Format data 

# def convert_df_to_tensor(df_node, df_edge, params):

#     """
#     Convert the data frames containing node and edge information 
#     to a torch tensor that can be used to feed neural 
#     """
#     # Sort the nodes by their indices
#     df_node_sorted = df_node.sort_values(by=df_node.columns[0])
#     n_node, n_edge = df_node_sorted.shape[0], df_edge.shape[0]
#     l1, l2 = [], []

#     # Update edge indices based on the new node order
#     node_id_map = {old_id: new_id for new_id, old_id in enumerate(df_node_sorted.index)}
#     for i in range(n_edge):
#         edge = df_edge.iloc[i]
#         u, v = node_id_map[str(int(edge[0]))], node_id_map[str(int(edge[1]))]
#         l1.extend([u, v])
#         l2.extend([v, u])   
#     edge_index = torch.tensor([l1, l2], dtype=torch.long)
#     max_value = df_node_sorted['dist'].max().max()

#     # Subtract the maximum value from each element in the DataFrame
#     df_node_sorted['dist'] -= max_value

#     tolerance = 1e-9
#     df_node_sorted['dist'] = df_node_sorted['dist'].apply(lambda x: 0 if np.abs(x) < tolerance else x)

#     x = torch.tensor(df_node_sorted.values, dtype=torch.float)
#     y = torch.tensor(params, dtype=torch.float)

#     data = Data(x=x, edge_index=edge_index, y=y)
#     return data



# # If you generated your own simulations using this GitHub repository, set load_data = False

# if (not load_data):

#     data_list  = []
#     print("Formating data...")
#     for n in tqdm(range(n_trees)):
#         df_node, df_edge = df_graph[n][0], df_graph[n][1] # get the node and edge information 
#         with (robjects.default_converter + pandas2ri.converter).context(): 
#             df_edge= robjects.conversion.get_conversion().rpy2py(df_edge)
#             df_node= robjects.conversion.get_conversion().rpy2py(df_node)
#             columns_to_drop = ['mean.edge','time.asym', 'clade.asym', 'descendant', 'ancestor']
#             df_node = df_node.drop(columns=columns_to_drop)
#         selected_indices = [0, 1]  # drop columns that are not needed
#         params = [df_param[i][n] for i in selected_indices]
#         data = convert_df_to_tensor(df_node, df_edge, params)
#         data_list.append(data)
#     print("Formating data... Done.")

#     file = open(fname, "wb") # file handler 
#     pickle.dump(data_list, file) # save data_list
#     print("Formated data saved.")

# else:

#     file = open(fname, "rb")
#     data_list = pickle.load(file)
# Use this file if you are working with the data from my simulations:
fname = "/data/graph-100k-cr_dist_tips_sorted_maxvalue_geomtensor.obj"
data_list  = []
with open(fname, "rb") as file:
    data_list = pickle.load(file)


print(data_list[0].x)
n_trees = len(data_list) # total number of trees of the dataset
# Choosing the tree indices for training, validation and test randomly 
ind = np.arange(0, n_trees) 
np.random.shuffle(ind) 

train_ind = ind[0:n_train]  
valid_ind = ind[n_train:n_train + n_valid]  
test_ind  = ind[n_train + n_valid:] 


# Splitting the dataset between training, validation and test. 
train_data = [data_list[i].to(device=device) for i in train_ind]
valid_data = [data_list[i].to(device=device) for i in valid_ind]
test_data  = [data_list[i].to(device=device) for i in test_ind]

# Converting the list to DataLoader
train_dl = DataLoader(train_data, batch_size = batch_size_max, shuffle = True)
valid_dl = DataLoader(valid_data, batch_size = batch_size_max, shuffle = False)
test_dl  = DataLoader(test_data , batch_size = 1, shuffle = False)


def to_dense_batch(x, batch=None, fill_value=0, max_num_nodes=2000):
    if batch is None and max_num_nodes is None:
        mask = torch.ones(1, x.size(0), dtype=torch.bool, device=x.device)
        return x.unsqueeze(0), mask

    batch_size = batch[-1].item() + 1
    num_nodes = scatter_add(batch.new_ones(x.size(0)), batch, dim=0, dim_size=batch_size)
    cum_nodes = torch.cat([batch.new_zeros(1), num_nodes.cumsum(dim=0)])
    tmp = torch.arange(batch.size(0), device=x.device) - cum_nodes[batch]
    idx = tmp + (batch * max_num_nodes)

    size = [batch_size * max_num_nodes] + list(x.size())[1:]
    out = torch.as_tensor(fill_value, device=x.device)
    out = out.to(x.dtype).repeat(size)
    out[idx] = x
    out = out.view([batch_size, max_num_nodes] + list(x.size())[1:])

    return out, num_nodes


class GNN_fast(torch.nn.Module):
    def __init__(self, n_in, n_out, n_hidden, n_gcn, p_dropout, ker_size, gcn_type='gin', residual=True):
        super(GNN_fast, self).__init__()

        self.gcn_type = gcn_type
        self.residual = residual
        self.n_parts = 10
        self.ker_size = ker_size
        self.p_dropout = p_dropout

        # Message Passing Layers
        self.message_passing_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # Projection for residual when dims change
        if self.residual and n_in != n_hidden:
            self.lin_proj = nn.Linear(n_in, n_hidden)
        else:
            self.lin_proj = None

        for i in range(n_gcn):
            in_channels = n_in if i == 0 else n_hidden
            if self.gcn_type == 'gin':
                nn_internal = nn.Sequential(
                    nn.Linear(in_channels, n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden)
                )
                self.message_passing_layers.append(GINConv(nn_internal, train_eps=True))
            elif self.gcn_type == 'gcn':
                self.message_passing_layers.append(GCNConv(in_channels, n_hidden))
            self.norms.append(nn.LayerNorm(n_hidden))

        # 1D Convolutional layers
        self.conv1 = nn.Conv1d(n_hidden, 2*n_hidden, kernel_size=ker_size, padding=ker_size//2)
        self.conv2 = nn.Conv1d(2*n_hidden, 4*n_hidden, kernel_size=ker_size, padding=ker_size//2)
        self.conv3 = nn.Conv1d(4*n_hidden, 8*n_hidden, kernel_size=ker_size, padding=ker_size//2)

        self.fc1 = nn.Linear(in_features=8*n_hidden*self.n_parts, out_features=100)
        self.fc2 = nn.Linear(100, n_out)
        self.dropout = nn.Dropout(p=p_dropout)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Residual identity projection if needed
        if self.residual:
            identity = self.lin_proj(x) if self.lin_proj is not None else x

        # Message passing
        for i, (conv, norm) in enumerate(zip(self.message_passing_layers, self.norms)):
            h = conv(x, edge_index)
            h = norm(h)
            h = F.relu(h)
            if self.residual:
                x = h + identity
                identity = x
            else:
                x = h

        # Convert to dense padded tensor
        x_dense, num_nodes = to_dense_batch(x, batch, max_num_nodes=2000)
        x_padded = x_dense.permute(0, 2, 1)

        x_padded = F.avg_pool1d(F.relu(self.conv1(x_padded)), kernel_size=2)
        x_padded = F.avg_pool1d(F.relu(self.conv2(x_padded)), kernel_size=2)
        x_padded = F.avg_pool1d(F.relu(self.conv3(x_padded)), kernel_size=2)

        B, C, N_effective = x_padded.shape
        valid_counts = (num_nodes // 8).clamp(min=1)

        node_indices = torch.arange(N_effective, device=x_padded.device).unsqueeze(0).expand(B, -1)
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


class WeightedLoss(nn.Module):
    def __init__(self, weight1, weight2):
        super(WeightedLoss, self).__init__()
        self.weight1 = weight1
        self.weight2 = weight2

    def forward(self, outputs, targets):
        output1, output2 = outputs[:, 0], outputs[:, 1]
        target1, target2 = targets[:, 0], targets[:, 1]

        loss1 = nn.L1Loss()(output1, target1)
        loss2 = nn.L1Loss()(output2, target2)

        weighted_loss = self.weight1 * loss1 + self.weight2 * loss2
        return weighted_loss


loss_fn = WeightedLoss(1,1)

# Defining training and validation loop 

def train(model, data):
    optimizer.zero_grad()
    out = model(data)
    batch_size = data.batch.max().item() + 1 # number of trees in the batch 
    target = data.y.reshape([batch_size, n_out])
    loss = loss_fn(out, target)
    loss.backward() 
    optimizer.step()
    return(loss)

def valid(model, data):
    out = model(data)
    batch_size = data.batch.max().item() + 1 # number of trees in the batch 
    target = data.y.reshape([batch_size, n_out])
    loss = loss_fn(out, target)
    return(loss)


# Setting up the training 

n_hidden = 8  # number of neurons in the hidden layers
p_dropout = 0.00  # dropout probability
n_epochs = 100  # maximum number of epochs for the training :100
patience = 5  # patience of the early stopping: normalement 3
n_layer  = 3
ker_size =5
epoch = 1
trigger = 0
last_loss = 100


n_in = data_list[0].num_node_features 
n_out = len(data_list[0].y)

# Defaults: use GIN and 3 conv layers like network version
gcn_type = os.environ.get('GNN_TYPE', 'gin')
n_gcn = int(os.environ.get('GNN_N_LAYERS', 3))
residual = True

model = GNN_fast(n_in, n_out, n_hidden, n_gcn, p_dropout, ker_size, gcn_type=gcn_type, residual=residual).to(device=device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
train_losses = []
valid_losses = []


# checkpoint path
checkpoint_dir = os.path.join('checkpoints', 'CRBD_GNN_pp')
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, 'CRBD_GNN_pp_best.pth')

# If checkpoint exists, load the model and don't train it
check= True
if check == True:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    start_time = time.time()
    n_param = 2
    pred_list, true_list = [[] for n in range(n_param)], [[] for n in range(n_param)]
    model.eval()
    for data in test_dl:
        out = model(data.to(device=device))
        pred_params = out.tolist()[0]
        true_params = data.y.tolist()
        for n in range(2):
            pred_list[n].append(pred_params[n])
            true_list[n].append(true_params[n])

    end_time = time.time()

    n = len(pred_list[0])
    error_qo1 = np.sum(np.abs(np.array(pred_list[0]) - np.array(true_list[0])))
    lambda_0 = np.sum(np.abs(np.array(pred_list[1]) - np.array(true_list[1])))
    print("Error q01: ", error_qo1/n)
    print("Error lambda0: ", lambda_0/n)

    pred_array = np.array(pred_list)        
    true_array = np.array(true_list)  

    np.save("pred_test_crbd_GNN_PhyloPool.npy", pred_array)
    np.save("true_test_crbd_GNN_PhyloPool.npy", true_array)

    sys.exit()

# Training loop 

while epoch < n_epochs and trigger <= patience:
    start_time = time.time()

    # Training 
    model.train()
    train_loss = []
    for step, data in enumerate(train_dl):
        data = data.to(device=device)
        loss = train(model, data) # train model and get loss
        loss = float(loss.to(device = "cpu"))
        train_loss.append(loss)
    
    mean_loss = np.mean(train_loss)
    print("Epoch %d - Train Loss %.4f" % (epoch, float(mean_loss)),  flush=True) # print progression 
    train_losses.append(np.mean(train_loss))

    # Validation 
    model.eval()
    valid_loss = []
    with torch.no_grad():
        for data in valid_dl:
            data = data.to(device=device)
            loss = valid(model, data) # train model and get loss
            loss = float(loss.to(device = "cpu"))
            valid_loss.append(loss)
    current_loss = np.mean(valid_loss)
    print("Epoch %d - Valid Loss %.4f" % (epoch, float(current_loss)), flush=True) # print progression 
    valid_losses.append(current_loss)


    end_time = time.time()  # End timer at the end of the epoch
    epoch_duration = end_time - start_time
    print("Epoch %d - Duration: %.2f seconds" % (epoch, epoch_duration), flush=True)  # Print epoch duration

    # Early stopping and checkpoint save on improvement
    if current_loss > last_loss:
        trigger += 1
    else:
        trigger = 0
        last_loss = current_loss
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': np.mean(train_loss),
                'valid_loss': current_loss
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved improved checkpoint to {checkpoint_path} (valid_loss={current_loss:.6f})")
        except Exception as e:
            print(f"Could not save checkpoint: {e}")

    epoch += 1




# Before final plotting/evaluation, load best checkpoint if present
if os.path.exists(checkpoint_path):
    try:
        ck = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        print(f"Loaded best checkpoint for final evaluation: {checkpoint_path}")
    except Exception as e:
        print(f"Failed to load checkpoint {checkpoint_path}: {e}")



n_param = 2
pred_list, true_list = [[] for n in range(n_param)], [[] for n in range(n_param)]
model.eval()
for data in test_dl:
    out = model(data.to(device=device))
    pred_params = out.tolist()[0]
    true_params = data.y.tolist()
    for n in range(2):
        pred_list[n].append(pred_params[n])
        true_list[n].append(true_params[n])

pred_np = np.array(pred_list)

file_path = "pred_crbd_GNN_PhyloPool.npy"

np.save(file_path, pred_np)   