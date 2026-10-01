import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import random
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter
# from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
# from functools import partial
from tqdm import tqdm
import numpy as np
import anndata as ad
import argparse
import time
# import json
import sys

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv

from functools import partial

from scipy.stats import pearsonr
from torch.utils.checkpoint import checkpoint

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

gcn_dim = 8

train_type = torch.float32

amp_dtype = torch.bfloat16 

def safe_corr(a, b):
    if (
        np.any(np.isnan(a))
        or np.any(np.isnan(b))
        or (a == a[0]).all()
        or (b == b[0]).all()
    ):
        return 0.0
    return pearsonr(a, b)[0]


pad_value = 1e-6
torch.set_num_threads(32)


class GeneGCNImputer(nn.Module):
    def __init__(self, hidden_dim, n_genes_in, n_genes_out, chunk_size=-1):
        super().__init__()
        self.gcn1 = GCNConv(1, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, 1)
        self.linear = nn.Linear(n_genes_in, n_genes_out)
        self.chunk_size = chunk_size

    def forward(self, x_cell, edge_index):
        """
        Args:
            x_cell: Tensor of shape (B, n_cells, n_genes_in)
            edge_index: LongTensor of shape (2, E)
        Returns:
            Tensor of shape (B, n_cells, n_genes_out)
        """
        B, n_cells, n_genes = x_cell.shape
        total_graphs = B * n_cells
        flat_cells = x_cell.reshape(total_graphs, n_genes)
        chunk_size = total_graphs if self.chunk_size <= 0 else self.chunk_size
        outputs = []

        for start in range(0, total_graphs, chunk_size):
            cell_chunk = flat_cells[start : start + chunk_size]
            graphs = [
                Data(x=cell_values.unsqueeze(-1), edge_index=edge_index)
                for cell_values in cell_chunk
            ]
            batch = Batch.from_data_list(graphs)

            out = self.gcn1(batch.x, batch.edge_index)
            out = torch.relu(out)
            out = F.dropout(out, p=0.3, training=self.training)
            out = self.gcn2(out, batch.edge_index)
            out = torch.relu(out)
            out = F.dropout(out, p=0.3, training=self.training)
            out = out.view(cell_chunk.size(0), n_genes)
            outputs.append(self.linear(out))

        return torch.cat(outputs, dim=0).view(B, n_cells, -1)


class GeneDecoder(nn.Module):
    
    def __init__(self, d_model, n_genes_out, num_heads, num_layers, K=256):
        super().__init__()
        if d_model % num_heads != 0:
            d_model += num_heads - d_model % num_heads
        self.d_model = d_model
        self.K = K
        self.n_genes_out = n_genes_out

        # K learned queries, not n_genes_out
        self.query_embed = nn.Parameter(torch.randn(K, d_model) * 0.02)

        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=num_heads, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

        # cell -> K mixture weights
        self.cell_to_k = nn.Linear(d_model, K)

        # map mixed latent -> genes
        self.out_proj = nn.Linear(d_model, n_genes_out)
        
    def forward(self, spatial_memory):
        B, L, D = spatial_memory.shape

        if D < self.d_model:
            spatial_memory = F.pad(spatial_memory, (0, self.d_model - D))
        elif D > self.d_model:
            spatial_memory = spatial_memory[:, :, :self.d_model]

        memory = spatial_memory                                # (B, L, D)
        tgt = self.query_embed.unsqueeze(0).expand(B, -1, -1)   # (B, K, D)
        
        def _dec(tgt, memory):
            return self.decoder(tgt=tgt, memory=memory)

        #factors = checkpoint(_dec, tgt, memory, use_reentrant=False)
        factors = _dec(tgt, memory)  # (B, K, D)
        factors = F.dropout(factors, p=0.2, training=self.training)


        w = F.softmax(self.cell_to_k(memory), dim=-1)           # (B, L, K)
        cell_latent = torch.bmm(w, factors)                     # (B, L, D)
        
        cell_latent = F.relu(cell_latent)
        cell_latent = F.dropout(cell_latent, p=0.2, training=self.training)

        out = self.out_proj(cell_latent)               # (B, L, G)
        
        return out



class SafeTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm1.eps = 1e-5
        self.norm2.eps = 1e-5


class SpatialTransformer(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super().__init__()

        if d_model % nhead != 0:
            d_model += nhead - d_model % nhead  # Ensure divisibility

        self.d_model = d_model

        self.encoder = nn.TransformerEncoder(
            SafeTransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True),
            num_layers=num_layers,
        )
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, L, D) ? cell features (e.g., expression)
        Returns:
            Tensor of shape (B, L, d_model) ? encoded cell representations
        """
        B, L, D = x.shape

        # Pad feature dimension if needed
        if D < self.d_model:
            x = F.pad(x, (0, self.d_model - D), value=pad_value)
        elif D > self.d_model:
            x = x[:, :, : self.d_model]  # truncate if too wide

        # Run transformer encoder
        x_encoded = self.encoder(x)

        return x_encoded  # shape: (B, L, d_model)


class SparseGeneCompletionModel(nn.Module):
    def __init__(
        self,
        n_cell,
        n_genes_in_short,
        n_genes_in_long,
        n_genes_out,
        gcn_chunk_size=-1,
        gcn_hidden_dim=gcn_dim,
    ):
        super().__init__()
        self.spatial_transformer = SpatialTransformer(
            d_model=n_genes_in_short, nhead=4, num_layers=1
        )
                
        K = 2
        while K < n_genes_out * 0.25:
            K = K*2 
        
        self.decoder = GeneDecoder(
            d_model=256,
            n_genes_out=n_genes_out,
            num_heads=4,
            num_layers=1,
            K=K
        )

        self.gcn_imputer = GeneGCNImputer(
            hidden_dim=min(gcn_hidden_dim, n_cell),
            n_genes_in=n_genes_in_long,
            n_genes_out=n_genes_out,
            chunk_size=gcn_chunk_size,
        )
        self.ensemble = nn.Linear(n_genes_out * 2, n_genes_out)

    def forward(self, gene_exp_short, gene_exp_long, gene_edge):
        # Run the edge-heavy GCN branch before the transformer/decoder branch so
        # PyG does not allocate its message tensors on top of retained attention activations.
        out_gcn = self.gcn_imputer(gene_exp_long, edge_index=gene_edge)

        # Let locations talk to each other
        spatial_context = checkpoint(
            self.spatial_transformer,
            gene_exp_short,
            use_reentrant=False,
        )  # (B, L, d_model)
        spatial_context = F.dropout(spatial_context, p=0.2, training=self.training)
        # Decode to predict full gene set
        out = checkpoint(
            self.decoder,
            spatial_context,
            use_reentrant=False,
        )  # (B, L, N)

        # Combine GCN imputed genes with transformer output
        out_cat = torch.cat([out, out_gcn], dim=-1)
        out_cat = F.dropout(out_cat, p=0.2, training=self.training)
        
        out = self.ensemble(out_cat)

        return out


class SparseGeneCompletionWithEdge(nn.Module):
    """Wrap the model so DataParallel replicates gene_edge instead of splitting it."""

    def __init__(self, model, gene_edge):
        super().__init__()
        self.model = model
        self.register_buffer("gene_edge", gene_edge.to(dtype=torch.long))

    def forward(self, gene_exp_short, gene_exp_long):
        return self.model(gene_exp_short, gene_exp_long, self.gene_edge)

class MultiChannelScDataset(Dataset):
    def __init__(self, data, n_predictor, n_predicted):
        super().__init__()
        self.graphs = data
        self.n_predictor = n_predictor
        self.n_predicted = n_predicted
        assert len(data) > 0 and data[0].shape[1] == n_predicted + n_predictor

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        data = torch.tensor(self.graphs[idx])
        return (
            data[:, : self.n_predictor],
            torch.cat(
                (
                    data[:, : self.n_predictor],
                    torch.zeros(size=(data.size(0), self.n_predicted)) - 1,
                ),
                dim=1,
            ),
            data[:, self.n_predictor :].to(dtype=train_type),
        )


def binary_matrix_to_index_tensor(binary_tensor, pad_value=pad_value, max_len=np.inf):
    """
    Convert binary tensor of shape (H, W, n_genes) to (H, W, K)
    where each entry is a list of gene indices that are 1.
    Pads with `pad_value` if number of active genes < K.
    """
    L, n_genes = binary_tensor.shape

    # Initialize output with pad_value
    index_tensor = torch.full((L, max_len), pad_value, dtype=torch.long)

    for l in range(L):
        active_indices = (binary_tensor[l] == 1).nonzero(as_tuple=True)[0]
        k = min(max_len, active_indices.shape[0])
        index_tensor[l, :k] = active_indices[:k] + 1

    indice_mask = index_tensor != pad_value
    return index_tensor, indice_mask


def combined_correlation_loss(pred, target, eps=1e-6, alpha=0.6, omega=0.3):
    """
    Combined correlation + MSE loss.
    - Correlation across genes (per cell)
    - Correlation across cells (per gene)
    
    Args:
        pred:   (B, N_cell, N_gene)
        target: same shape
        eps:    small constant to avoid divide-by-zero
        alpha:  weight for gene-wise vs. cell-wise correlation
        omega:  weight for MSE term
    """
    # ---- Gene-wise correlation ----
    
    pred = pred.float()
    target = target.float()
    
    
    pred_cg = pred - pred.mean(dim=-1, keepdim=True)
    targ_cg = target - target.mean(dim=-1, keepdim=True)

    num_g = (pred_cg * targ_cg).sum(dim=-1)
    den_g = torch.sqrt(pred_cg.square().sum(dim=-1).clamp_min(eps)) * \
            torch.sqrt(targ_cg.square().sum(dim=-1).clamp_min(eps))
    corr_gene = num_g / den_g
    loss_gene = 1.0 - corr_gene.mean()

    # ---- Cell-wise correlation ----
    pred_cc = pred - pred.mean(dim=1, keepdim=True)
    targ_cc = target - target.mean(dim=1, keepdim=True)

    num_c = (pred_cc * targ_cc).sum(dim=1)
    den_c = torch.sqrt(pred_cc.square().sum(dim=1).clamp_min(eps)) * \
            torch.sqrt(targ_cc.square().sum(dim=1).clamp_min(eps))
    corr_cell = num_c / den_c
    loss_cell = 1.0 - corr_cell.mean()

    # ---- Combine ----
    corr_loss = alpha * loss_gene + (1 - alpha) * loss_cell
    return (1 - omega) * corr_loss + omega * F.mse_loss(pred, target)



def train(
    model,
    X_short,
    X_long,
    y,
    optimizer,
    criterion,
    device="cuda",
):
    X_short = X_short.to(device, dtype=train_type, non_blocking=True)
    X_long = X_long.to(device, dtype=train_type, non_blocking=True)
    y = y.to(device, dtype=train_type, non_blocking=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    device_type = "cuda" if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    autocast_enabled = device_type == "cuda"
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled):
        out = model(X_short, X_long)
        loss = criterion(out, y)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss


@torch.no_grad()


def evaluate(
    model,
    X_short,
    X_long,
    y,
    criterion,
    device="cuda",
):
    X_short = X_short.to(device, dtype=train_type, non_blocking=True)
    X_long = X_long.to(device, dtype=train_type, non_blocking=True)
    y = y.to(device, dtype=train_type, non_blocking=True)
    model.eval()

    out = model(X_short, X_long)
    loss = criterion(out, y)

    return loss, out

class EarlyStopper:


    def __init__(self, patience=10, min_delta=1e-4, verbose=False):
        """
        Args:
            patience (int): number of epochs to wait for improvement before stopping
            min_delta (float): minimum improvement to be considered as progress
            verbose (bool): print info when stopping
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.best_loss = float('inf')
        self.counter = 0
        self.should_stop = False

    def __call__(self, current_loss):
        """Call this each epoch with the latest validation loss."""
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f"Early stopping triggered (no improvement for {self.patience} epochs).")

        print("best_loss:", self.best_loss, "counter:", self.counter)

def main(args):
    global amp_dtype

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    resume = args.resume
    device = args.device
    requested_gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip() != ""]
    if args.multi_gpu and str(device).startswith("cuda") and requested_gpu_ids:
        device = f"cuda:{requested_gpu_ids[0]}"

    if str(device).startswith("cuda") and torch.cuda.is_available():
        cuda_index = torch.device(device).index
        if cuda_index is not None:
            torch.cuda.set_device(cuda_index)
        if not torch.cuda.is_bf16_supported():
            amp_dtype = torch.float16
            print("BF16 autocast is not supported on this CUDA device; using FP16 autocast.")

    batch_size = args.batch_size
    if args.multi_gpu and batch_size < 2:
        print("--multi_gpu is enabled with batch_size < 2; only one GPU may receive work per batch. Use --batch_size 2 for two GPUs if VRAM allows.")
    learning_rate = 3e-4
    min_delta = 4e-4
    epochs = args.epochs
    log_dir = os.path.join(
        os.path.dirname(os.path.abspath(args.model_path)), "tensorboard"
    )
    writer = SummaryWriter(log_dir=log_dir)

    adata_small = ad.read_h5ad(
        args.predictor_file
    )

    adata_large = ad.read_h5ad(
        args.predicted_file
    )

    n_predictor = adata_small.shape[1]
    n_predicted = adata_large.shape[1]

    model_path = args.model_path
    train_folder = args.sample_folder
        
    sample_files = sorted(
        p for p in os.listdir(train_folder) if p.endswith(".npy")
    )
    train_set = [
        np.load(os.path.join(train_folder, p), allow_pickle=True)
        for p in tqdm(sample_files, file=sys.stdout)
    ]
    n_genes = train_set[0].shape[1]
    n_cell = len(train_set[0])

    print(f"n_cell: {n_cell}, n_genes: {n_genes}")

    train_set, test_set = train_test_split(train_set, test_size=0.2, random_state=args.seed)

    train_dataset = MultiChannelScDataset(train_set, n_predictor, n_predicted)
    test_dataset = MultiChannelScDataset(test_set, n_predictor, n_predicted)

    pin_memory = str(device).startswith("cuda") and torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, pin_memory=pin_memory)

    base_model = SparseGeneCompletionModel(
        n_cell,
        n_genes_in_short=n_predictor,
        n_genes_in_long=n_predictor + n_predicted,
        n_genes_out=n_genes - n_predictor,
        gcn_chunk_size=args.gcn_chunk_size,
        gcn_hidden_dim=args.gcn_dim,
    )

    early_stopper = EarlyStopper(patience=7, min_delta=min_delta, verbose=True)
    gene_edge = torch.load(args.edge_file, map_location="cpu")
    if args.max_edges > 0 and gene_edge.size(1) > args.max_edges:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.edge_sample_seed)
        keep = torch.randperm(gene_edge.size(1), generator=generator)[: args.max_edges]
        gene_edge = gene_edge[:, keep].contiguous()
        print(f"Subsampled gene edges to {gene_edge.size(1)} directed edges.")
    else:
        print(f"Using {gene_edge.size(1)} directed gene edges.")
    base_model = base_model.to(device)
    model = SparseGeneCompletionWithEdge(base_model, gene_edge).to(device)

    if args.multi_gpu and str(device).startswith("cuda"):
        if torch.cuda.device_count() < 2:
            print("--multi_gpu requested, but fewer than 2 CUDA devices are visible; using one GPU.")
        else:
            if not requested_gpu_ids:
                requested_gpu_ids = list(range(torch.cuda.device_count()))
            model = nn.DataParallel(model, device_ids=requested_gpu_ids, output_device=requested_gpu_ids[0])
            device = f"cuda:{requested_gpu_ids[0]}"
            print(f"Using DataParallel on CUDA devices: {requested_gpu_ids}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = combined_correlation_loss

    # enhance cell correlation
    # criterion = partial(combined_correlation_loss, alpha=0.1, omega=0.1)

    best_loss = float("inf")

    start_epoch = 0

    # If checkpoint exists, load it
    checkpoint_path = model_path
    if resume and os.path.exists(checkpoint_path):
        print("Loading checkpoint to resume training...")
        checkpoint = torch.load(checkpoint_path)

        load_target = model.module.model if isinstance(model, nn.DataParallel) else model.model
        load_target.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_loss = checkpoint["loss"]

        print(f"Resumed from epoch {start_epoch}, best loss so far: {best_loss:.4f}")

    for epoch in range(epochs):
        epoch += 1
        start = time.time()
        train_running_loss = 0.0
        pbar = tqdm(train_loader, total=len(train_loader), file=sys.stdout)
        for i, (Xs, Xl, y) in enumerate(pbar):
            loss = train(
                model,
                Xs,
                Xl,
                y,
                optimizer,
                criterion,
                device=device,
            )
            train_running_loss += loss.item()
            pbar.set_description(f"Epoch {epoch}, Loss: {train_running_loss/(i+1):.6f}")

        train_loss = train_running_loss / len(train_loader)

        test_running_loss = 0.0

        pbar = tqdm(test_loader, total=len(test_loader), file=sys.stdout)
    
        for i, (Xs, Xl, y) in enumerate(pbar):
            loss, out = evaluate(
                model,
                Xs,
                Xl,
                y,
                criterion,
                device=device,
            )
            test_running_loss += loss.item()
            
            pbar.set_description(
                f"Test Loss: {test_running_loss/(i+1):.6f} Best Loss: {best_loss:.6f}"
            )

        test_loss = test_running_loss / len(test_loader)

        if test_loss < best_loss:
            best_loss = test_loss
            print(f"best model found at epoch {epoch}, loss: {best_loss:.4f}")
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": (model.module.model if isinstance(model, nn.DataParallel) else model.model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
            }
            torch.save(checkpoint, model_path)


        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/test", test_loss, epoch)

        writer.flush()
        
        end = time.time()
        duration = end - start
        print(f"{epoch}/{epochs} epoch time: {duration} ETA: {(epochs - epoch) * duration}")
        
        early_stopper(test_loss)

        if early_stopper.should_stop:
            print("Early stopping triggered.")
            break
        
        if torch.cuda.is_available():
            visible_gpu_ids = requested_gpu_ids if args.multi_gpu and requested_gpu_ids else [torch.cuda.current_device()]
            for gpu_idx in visible_gpu_ids:
                free_b, total_b = torch.cuda.mem_get_info(gpu_idx)
                print(f"GPU {gpu_idx} VRAM: total {total_b/2**30:.2f} GB | free {free_b/2**30:.2f} GB | used {(total_b-free_b)/2**30:.2f} GB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint if available.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs."    )
    parser.add_argument("--predictor_file", type=str, required=True, help="Path to the predictor h5ad file.")
    parser.add_argument("--predicted_file", type=str, required=True, help="Path to the predicted h5ad file.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to save/load the model checkpoint.")
    parser.add_argument("--sample_folder", type=str, required=True, help="Folder containing training samples.")
    parser.add_argument("--edge_file", type=str, required=True, help="Path to the gene edge index file.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for training (e.g., 'cpu', 'cuda:0').")
    parser.add_argument("--batch_size", type=int, default=1, help="Training/validation batch size. Use at least 2 to split work across 2 GPUs.")
    parser.add_argument("--multi_gpu", action="store_true", help="Use torch.nn.DataParallel for training and validation across multiple CUDA GPUs.")
    parser.add_argument("--gpu_ids", type=str, default="0,1", help="Comma-separated CUDA device ids for --multi_gpu, e.g. 0,1.")
    parser.add_argument("--gcn_chunk_size", type=int, default=-1, help="Number of cell-level GCN graphs to batch at once. Use -1 to disable chunking.")
    parser.add_argument("--gcn_dim", type=int, default=8, help="Hidden dimension for the gene GCN. Lower values reduce VRAM usage.")
    parser.add_argument("--max_edges", type=int, default=-1, help="Randomly cap directed gene edges loaded for training. Use -1 for all edges.")
    parser.add_argument("--edge_sample_seed", type=int, default=42, help="Random seed used when --max_edges caps the edge graph.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for model initialization, data splits, and training.")
    

    args = parser.parse_args()
    
    main(args)
