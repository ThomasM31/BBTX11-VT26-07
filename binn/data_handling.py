import os
import sys
from pathlib import Path
import json

# Own files
sys.path.append(os.path.abspath("..")) # so we can import binn_model, binn_training
from binn.binn_model import BINN
from binn import binn_training as bt


import optuna
import anndata as ad
from anndata.experimental import AnnCollection, AnnLoader
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import pandas as pd, numpy as np
from scipy.sparse import csr_matrix
import torch.nn as nn
import torch
import scanpy as sc
from sklearn.model_selection import StratifiedKFold
import scipy
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Callable, Union
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             balanced_accuracy_score, f1_score, matthews_corrcoef,
                             log_loss, brier_score_loss)

@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable                    # fn(y_true, y_input) -> float
    uses_proba: bool                # True: probabilities, False: 0/1 predictions
    greater_is_better: bool = True
    threshold: float = 0.5          # only used when uses_proba=False

    def __call__(self, y_true, probs) -> float:
        y_in = probs if self.uses_proba else (probs >= self.threshold).astype(int)
        return float(self.fn(y_true, y_in))

    @property
    def direction(self) -> str:     # for optuna.create_study
        return "maximize" if self.greater_is_better else "minimize"

    def best_index(self, curve) -> int:   # for picking the epoch
        return int(np.argmax(curve) if self.greater_is_better else np.argmin(curve))

METRICS = {
    "roc_auc":           Metric("roc_auc", roc_auc_score, uses_proba=True),
    "average_precision": Metric("average_precision", average_precision_score, uses_proba=True),
    "log_loss":          Metric("log_loss", log_loss, uses_proba=True, greater_is_better=False),
    "brier":             Metric("brier", brier_score_loss, uses_proba=True, greater_is_better=False),
    "accuracy":          Metric("accuracy", accuracy_score, uses_proba=False),
    "balanced_accuracy": Metric("balanced_accuracy", balanced_accuracy_score, uses_proba=False),
    "f1":                Metric("f1", f1_score, uses_proba=False),
    "mcc":               Metric("mcc", matthews_corrcoef, uses_proba=False),
}

def get_metric(metric: Union[str, Metric]) -> Metric:
    if isinstance(metric, Metric):
        return metric
    if metric not in METRICS:
        raise ValueError(f"Unknown metric '{metric}'. Options: {list(METRICS)}")
    return METRICS[metric]

def data_concatenate(acollection : AnnCollection):
    """
    Concatenate the AnnCollection to a single AnnData object
    """
    adata_conc = ad.concat(acollection, label="cell_type_low_res")
    return adata_conc
    
def train_test_adatasplit(train_adata: ad.AnnData, test_adata: ad.AnnData):
    """
    Creates the train/test split for the input anndata
    """
    X_train = train_adata.X
    y_train = train_adata.obs["AD_status"]
    X_test = test_adata.X
    y_test = test_adata.obs["AD_status"]

    return X_train, y_train, X_test, y_test

def process_completed_data(datasets: dict) -> dict:
    """
    Copy pseudobulked layer from large anndata files
    """
    datasets_proc = {}
    for label, dataset in datasets.items():
        print(f"fetching pseudo from {label}")
        # fetch pseudo-batched & preprocessed data
        datasets_proc[label] = dataset.uns['pseudo'].copy()
    return datasets_proc

def transpose_datasets(datasets:dict) -> dict:
    """
    Transposition necessary for feeding into network
    """
    datasets_t = {}
    for celltype in datasets.keys():
        adata_t = datasets[celltype].T
        datasets_t[celltype] = adata_t
        
    return datasets_t

def make_annloader(adata: ad.AnnData, batch_size: int, shuffle: bool) -> AnnLoader:
    """
    AnnLoader whose AD_status labels are turned into a numpy array before AnnLoader's default
    torch converter runs. torch.tensor() on a pd.Series with a string index (e.g. patient IDs)
    fails on pandas >= 3, since positional Series indexing was removed.
    """
    convert = {"obs": {"AD_status": lambda s: np.asarray(s, dtype=np.float32)}}
    return AnnLoader(adata, batch_size=batch_size, shuffle=shuffle, convert=convert)

def create_dataloaders(train_adata: ad.AnnData,
                       test_adata: ad.AnnData,
                       batch_size: int) -> tuple[AnnLoader, AnnLoader]:
    """
    Create dataloaders using built in loader for AnnData
    """
    train_loader = make_annloader(train_adata, batch_size=batch_size, shuffle=True)
    test_loader = make_annloader(test_adata, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def create_generalizability_dataloader(adata: ad.AnnData, batch_size: int) -> AnnLoader:
    data_loader = make_annloader(adata, batch_size=batch_size, shuffle=False)
    return data_loader

def save_data(datasets: dict, filepath: str) -> None:
    """
    Saves anndata dataset to filepath
    """
    for label in list(datasets.keys()):
        print(f'Writing "{label}" to file.')
        to = os.path.join(filepath, f'{label}.h5ad')
        # Save individual files
        datasets[label].write_h5ad(to)

def read_masks(mask_paths, print_shapes=False) -> dict:
    """
    Reads all available masks into dict
    """
    mask_dict = {}
    for i, mask_path in enumerate(mask_paths):
        df = pd.read_csv(mask_path, index_col=0)
        mask_dict.update({f"df{i}": df})
        if print_shapes:
            print(f"Matrix {i} shape: {df.shape}")
    return mask_dict

def compute_features(masks:dict, device) -> tuple[list, int, list, list]:
    """
    Extract biological layer information for the BINN. 
    Returns:
        mask_matrix_list(list): List of mask matrices in order

        in_features(integer): Number of input featues (e.g. number of relevant genes).

        layer_list(list of integers): A list defining the number of neurons in each
            biological layer. The length of the list determines the amount of layers.

        mask_list(list of torch.Tensor): A list of binary tensors used to restrict the 
            connectivity between layers.
            Mask 0 shape: (layer_list)
    """
    #Extracting pure number representation matrices
    mask_matrix_list = [masks[mask].to_numpy() for mask in masks]
    # Starting amount of features
    in_features = masks["df0"].shape[0]
    # Extract layer dimensions
    layers_list = [masks[mask].shape[1] for mask in masks]

    # Conversion for mask matrix list, creates tensors for BINN, transposed
    tensor_masks = [torch.tensor(mask).float().t() for mask in mask_matrix_list]
    # Put on device
    tensor_masks = [mask.to(device) for mask in tensor_masks]

    print(f"input features: {in_features}")
    print(f"layer list: {layers_list}")

    return mask_matrix_list, in_features, layers_list, tensor_masks

def inf_check(adata: ad.AnnData) -> None:
    """
    Check input anndata for NaNs and inf. values
    """
    # Check for NaNs in the matrix
    has_nan = np.isnan(adata.X).any()
    print(f"Are there NaNs in the data? {has_nan}")

    # Check for Infinite values
    has_inf = np.isinf(adata.X).any()
    print(f"Are there Infs in the data? {has_inf}")

def subset_genes(datasets: dict, input_masks: pd.DataFrame) -> dict:
    """
    Subsets the adatas to only include genes present in BINN.
    Drops any HVGs that are not part of the BINN's pathways.
    """
    target_genes = list(input_masks.index)
    datasets_aligned = {}

    for label in list(datasets.keys()):
        adata = datasets[label]
        # Find the intersection of genes
        overlapping_genes = [g for g in target_genes if g in adata.var_names]
        
        # Subset the dataset
        adata_aligned = adata[:, overlapping_genes].copy()
        # Update dictionary
        datasets_aligned.update({label: adata_aligned})

        print(f"Overlapping genes kept: {adata_aligned.n_vars} for {label}")
        #print(f"Genes dropped: {adata.n_vars - adata_aligned.n_vars}\n")

    return datasets_aligned

def pad_align_data(datasets: dict, input_masks: pd.DataFrame) -> dict:
    """
    Pads the adatas with sparse zero vectors for missing target genes,
    returns: adatas sorted in alphabetical order. 
    """
    target_genes = list(input_masks.index)
    sorted_target_genes = sorted(list(target_genes))
    datasets_padded = {}

    for label in list(datasets.keys()):
        adata = datasets[label]
        missing_genes = list(set(sorted_target_genes) - set(adata.var_names)) 

        # Create the sparse zero matrix for missing genes
        if len(missing_genes) > 0:
            zero_data = csr_matrix((adata.n_obs, len(missing_genes)), dtype=np.float32)
            
            # convert back to adata
            adata_missing = ad.AnnData(X=zero_data, obs=adata.obs)
            adata_missing.var_names = missing_genes
            
            # Concatenate the existing data with the missing zero-padded data
            adata_padded = ad.concat([adata, adata_missing], axis=1, merge='same')
        else:
            adata_padded = adata.copy()
            
        # Reorder the columns to match alphabetical target list
        adata_ordered = adata_padded[:, sorted_target_genes].copy()

        # add padded adata to datasets
        datasets_padded.update({label: adata_ordered})
        
        #print(f"Final shape: {adata_ordered.shape}\n")
    return datasets_padded

def create_global_with_missing_patients(datasets_dict: dict) -> dict:
    """
    Concatenates adata to desired shape (427,945) across celltypes
    Args:
        datasets_dict: dict of adatas per low res celltype (preprocessed + aligned)

    """    
    all_subjects = set()
    for adata in datasets_dict.values():
        all_subjects.update(adata.obs_names)
    
    master_subjects = sorted(list(all_subjects)) 
    # Let's ensure gene_names are clean strings
    gene_names = list(datasets_dict[list(datasets_dict.keys())[0]].var_names.astype(str))
    print(f"  Total unique subjects found: {len(master_subjects)}")

    global_df = pd.DataFrame(0.0, index=master_subjects, columns=gene_names)
    total_cells_series = pd.Series(0, index=master_subjects)

    for cell_type, adata in datasets_dict.items():
        # Ensure var_names are strings to match gene_names
        adata.var_names = adata.var_names.astype(str)
        
        current_df = pd.DataFrame(
            adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
            index=adata.obs_names,
            columns=adata.var_names
        )
        
        # SAFE ALIGNMENT: Force both rows AND columns to match exactly
        current_df_aligned = current_df.reindex(index=master_subjects, columns=gene_names, fill_value=0.0)
        
        # SAFE ADDITION: .add() is much safer than += 
        global_df = global_df.add(current_df_aligned, fill_value=0.0)
        
        cell_counts = adata.obs['n_obs_mean'].reindex(master_subjects, fill_value=0)
        total_cells_series = total_cells_series.add(cell_counts, fill_value=0)
        
        print(f"  + Added {cell_type} ({len(adata)} subjects)")

    # SAFETY CHECK: Did Pandas introduce NaNs?
    if global_df.isna().sum().sum() > 0:
        print("  [!] WARNING: NaNs detected immediately after Pandas aggregation.")
        global_df = global_df.fillna(0.0)

    global_adata = ad.AnnData(X=csr_matrix(global_df.values))
    global_adata.obs_names = global_df.index.astype(str)
    global_adata.var_names = global_df.columns.astype(str)

    # Restore AD_status
    master_label_map = {}
    for adata in datasets_dict.values():
        current_map = adata.obs['AD_status'].to_dict()
        master_label_map.update(current_map)

    global_adata.obs['subject'] = global_adata.obs_names
    global_adata.obs['AD_status'] = global_adata.obs_names.map(master_label_map)
    global_adata.obs['total_cells_all_types'] = total_cells_series.values

    # SAFETY CHECK: The "Dead Patient" Check
    # If a patient has 0 counts, normalize_total will crash the matrix.
    row_sums = np.array(global_adata.X.sum(axis=1)).flatten()
    dead_patients = np.where(row_sums == 0)[0]
    
    if len(dead_patients) > 0:
        print(f"Removing {len(dead_patients)} patients with absolutely ZERO counts to prevent NaN Cascade!")
        global_adata = global_adata[row_sums > 0].copy()

    # fetch sparse matrix into memory
    dense_matrix = global_adata.X.toarray() if hasattr(global_adata.X, 'toarray') else global_adata.X
    
    # SAFETY CHECK: Negative Values
    if np.any(dense_matrix < 0):
         print("CRITICAL WARNING: Negative values found BEFORE log1p! Input datasets already scaled?")

    # Calculate variance
    variance = np.var(dense_matrix, axis=0)
    zero_var_genes = np.where(variance == 0)[0]

    # Remove genes with no variance (no information)
    if len(zero_var_genes) > 0:
        print(f"  [!] Removing {len(zero_var_genes)} genes with zero variance...")
        global_adata = global_adata[:, variance > 0].copy()

    # Normalization Pipeline
    # TODO: Change ??
    print("Running Scanpy normalization...")
    sc.pp.normalize_total(global_adata, target_sum=1e4)
    sc.pp.log1p(global_adata)
    #sc.pp.scale(global_adata, max_value=10)

    # Final verification
    #if np.isnan(global_adata.X).any():
    #    print("FAILURE: Matrix still contains NaNs after scaling.")
    #else:
    #    print("Matrix is clean.")

    print(f"Done! Final Global shape: {global_adata.shape}")
    return global_adata

def create_global_from_gen_data(gen_adata: ad.AnnData) -> dict:
    """
    Prepares generalizability data for the dataloader by ensuring 
    the index is set to subjects and wrapping in a dictionary.
    """
    # Use 'subject' as the index for consistency with the global pipeline
    if 'subject' in gen_adata.obs.columns:
        gen_adata.obs.index = gen_adata.obs['subject'].astype(str)
    
    # In the absence of cell types, we treat the dataset as a single 'all' group
    return {'all': gen_adata}

def scaling_no_leakage(train_adata: ad.AnnData, test_adata: ad.AnnData) -> tuple[ad.AnnData, ad.AnnData]:
    """
    Scaling after train test split to minimize leakage
    """
    scaler = StandardScaler()

    # Check if data is sparse, convert to dense if necessary for standard scaling
    if scipy.sparse.issparse(train_adata.X):
        train_X = train_adata.X.toarray()
        test_X = test_adata.X.toarray()
    else:
        train_X = train_adata.X
        test_X = test_adata.X

    # Fit on train, transform BOTH
    train_adata.X = scaler.fit_transform(train_X)
    test_adata.X = scaler.transform(test_X)

    # Stops extreme outliers from destroying your BINN's gradients
    train_adata.X[train_adata.X > 10] = 10
    test_adata.X[test_adata.X > 10] = 10

    return train_adata, test_adata

def rollup_to_patient_level(datasets: dict, 
                            label_col: str = 'label', 
                            label_map: dict = None, 
                            keep_unmapped: bool = False) -> dict:
    """
    Pseudobulk per patient only.
    Maps label_col to a numeric AD_status via label_map (default AD=1, NCI=0).
    Rows with labels not in label_map are dropped, unless keep_unmapped=True,
    in which case they are kept with AD_status = NaN (e.g. MCIP for inference only).
    """
    label_map = {'NCI': 0.0, 'AD': 1.0} if label_map is None else label_map
    patient_level_datasets = {}
    
    for name in datasets.keys():
        adata = datasets[name]
        print(f"Rolling up '{name}'...")

        if not keep_unmapped:
            keep = adata.obs[label_col].astype(str).isin(label_map.keys()).to_numpy()
            if not keep.all():
                dropped = adata.obs.loc[~keep, label_col].astype(str).value_counts().to_dict()
                print(f"  Dropping rows with labels {dropped}")
            adata = adata[keep]

        # Mean expression per subject
        # Use .X (standardized in preprocessing), not layers['mean'] (unscaled copy)
        subjects = adata.obs_names.astype(str).to_numpy()
        X = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
        df = pd.DataFrame(
            X,
            index=subjects,
            columns=adata.var_names
        )
        meaned_df = df.groupby(level=0).mean()
        
        patient_pseudo = ad.AnnData(X=meaned_df.values)
        patient_pseudo.obs_names = meaned_df.index.astype(str)
        patient_pseudo.var_names = meaned_df.columns.astype(str)
        
        # Re-attach metadata
        obs = adata.obs.reset_index(drop=True).assign(
            subject=subjects,
            **{label_col: adata.obs[label_col].astype(str).to_numpy()}
        )
        meta = obs.groupby('subject').agg({
            label_col: 'first',
            'n_obs_aggregated': 'mean'
        }).loc[patient_pseudo.obs_names]

        patient_pseudo.obs['subject'] = patient_pseudo.obs_names
        patient_pseudo.obs['n_obs_mean'] = meta['n_obs_aggregated'].to_numpy()
        patient_pseudo.obs[label_col] = pd.Categorical(meta[label_col].to_numpy())
        patient_pseudo.obs['AD_status'] = meta[label_col].map(label_map).to_numpy(dtype=np.float32)

        patient_pseudo.X = csr_matrix(patient_pseudo.X)
        patient_level_datasets[name] = patient_pseudo
        
    return patient_level_datasets

def rollup_generalizability_data(datasets: dict) -> dict:
    for label, adata in datasets.items():
        adata.X = csr_matrix(adata.X)
        datasets[label] = adata
    return datasets

def poison_scanner(dataloader: AnnLoader, device) -> None:
    """
    Checks for NaN, extreme values
    """
    for i, batch in enumerate(dataloader):
        inputs = batch.X.float().to(device)
        if type(batch.obs["AD_status"]) is pd.Series:
            labels = torch.tensor(batch.obs['AD_status'].values.astype(float)).float().reshape(-1, 1).to(device)
        else:
            labels = batch.obs['AD_status'].detach().clone().float().reshape(-1, 1).to(device)
        # Check for NaNs
        if torch.isnan(inputs).any():
            print(f"CRITICAL ERROR: NaN found in inputs at batch {i}!")
            break
        
        # Check for extreme outliers
        max_val = inputs.max().item()
        min_val = inputs.min().item()
        if max_val > 50.0 or min_val < -50.0:
            print(f"WARNING: Extreme values in batch {i} -> Max: {max_val:.2f}, Min: {min_val:.2f}")
            
        # Check for label NaNs
        if torch.isnan(labels).any():
            print(f"CRITICAL ERROR: NaN found in labels at batch {i}!")
            break
    
    print("No poison found!")

def renormalize(datasets:dict) -> dict:
    """
    Renormalize data after summing raw counts per subject
    """
    for label, adata in datasets.items():
        # Verification of the matrix range
        raw_max = adata.X.max()
        
        # Run the pipeline (Ignore the warning)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=10)
        
        scaled_max = adata.X.max()
        scaled_mean = adata.X.mean()
        
        print(f"--- {label} ---")
        print(f"Pre-scaling Max: {raw_max:.2f}")
        print(f"Post-scaling Max: {scaled_max:.2f} (Should be near 10)")
        print(f"Post-scaling Mean: {scaled_mean:.4f} (Should be near 0)")
    return datasets

def create_model(in_features:int, 
                 layers_list:list, 
                 tensor_masks:list, 
                 device, 
                 lr:float, 
                 weight_decay:float,
                 dropout:float,
                 activation_fn=nn.LeakyReLU(0.1),
                 epochs:int = 400
                 ):
    """
    Instantiate BINN and accompanying criterion, optimizer and scheduler
    """
    model = BINN(in_features=in_features,
                  layers_list=layers_list,
                  mask_list=tensor_masks,
                  dropout=dropout,
                  activation_fn=activation_fn).to(device)
                  #dropout_p=dropout_opt)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # set T_max to nr of epochs to give a single smooth decay instead of cycling
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    return model, criterion, optimizer, scheduler

def training_loop(model: BINN, 
                  train_loader: AnnLoader, 
                  test_loader: AnnLoader, 
                  criterion, 
                  optimizer, 
                  device, 
                  scheduler, 
                  epochs:int,
                  save_path: Path,
                  data_info: str,
                  time: str,
                  patience=10
                  ) -> dict:
    """
    Performs the entire training & testing loop over the epochs
    """
    # Metrics dictionary
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    # Metrics for early stopping
    best_test_acc = 0.0
    epochs_without_improvement = 0

    for epoch in range(epochs):
        train_loss, train_acc = bt.train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = bt.test_one_epoch(model, test_loader, criterion, device)
        
        scheduler.step() #test_loss som argument?
        
        print(f"Epoch {epoch:3d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} || "
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
        
        # Save metrics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            epochs_without_improvement = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, save_path / f"{time}_best_model_{data_info}.pt")

            print(f"New best model saved! test_acc = {test_acc:.4f}")

        else:
            epochs_without_improvement += 1

        # EARLY STOPPING
        if epochs_without_improvement >= patience:
            print("Early stopping triggered!")
            history.update({"best_test_acc": best_test_acc})
            break
    
    return history

def train_fixed_epochs(model, 
                       train_loader, 
                       criterion, 
                       optimizer, 
                       scheduler, 
                       device,
                       n_epochs: int, 
                       save_path: Path, 
                       data_info: str, 
                       time: str,
                       monitor_loader=None
                       ) -> dict:
    """Train for exactly n_epochs. monitor_loader is logged only, never used for decisions."""
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    for epoch in range(n_epochs):
        tl, ta = bt.train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        history['train_loss'].append(tl)
        history['train_acc'].append(ta)
        
        if monitor_loader is not None:
            ml, ma = bt.test_one_epoch(model, monitor_loader, criterion, device)
            history['test_loss'].append(ml)
            history['test_acc'].append(ma)
    
    torch.save(
        {'epoch': n_epochs - 1, 
         'model_state_dict': model.state_dict()},
          save_path / f"{time}_final_model_{data_info}.pt")
    
    return history

def load_model(model:BINN, save_path: Path, data_info:str, time:str):
    """
    Loads previously found best model
    """
    device = next(model.parameters()).device
    checkpoint = torch.load(save_path / f"{time}_best_model_{data_info}.pt", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded best model from epoch {checkpoint['epoch']} with testing accuracy: {checkpoint['test_acc']:.4f}")
    return model
        

def generalizability_test(model: BINN, 
                          gen_loader: AnnLoader, 
                          criterion, 
                          device,
                          save:bool = False) -> tuple:
    
    # Run the test loop
    gen_loss, gen_acc = bt.test_one_epoch(
        model=model, 
        test_loader=gen_loader, 
        criterion=criterion, 
        device=device,
        save=save
    )

    return (gen_loss, gen_acc)

def find_dead_outputs(model, mask_matrix_list):
    """
    Finds and returns the indices of structurally dead nodes in the masks.
    """
    dead_nodes_dict = {}
    
    for i in range(len(mask_matrix_list)):
        mask = getattr(model, f'mask_{i}')
        
        # Calculate sum along the correct dimension
        dim_to_sum = 1 if mask.shape[1] > mask.shape[0] else 0
        connections_per_node = mask.sum(dim=dim_to_sum)
        
        # Find exactly where the sum is 0
        dead_mask = (connections_per_node == 0)
        dead_indices = torch.nonzero(dead_mask).squeeze()
        
        # Format the output cleanly
        if dead_indices.numel() > 0: # If there is at least 1 dead node
            # Convert to a list (handles both single and multiple dead nodes)
            indices_list = dead_indices.tolist() if dead_indices.dim() > 0 else [dead_indices.item()]
            print(f"Layer {i} has {len(indices_list)} dead node(s) at index/indices: {indices_list}")
            dead_nodes_dict[f'Layer_{i}'] = indices_list
        else:
            print(f"Layer {i} has no dead outputs.")
            
    return dead_nodes_dict

def show_dead_nodes(dead_nodes_dict:dict, masks) -> None:
    """
    Print which biological nodes are dead in the BINN
    """
    for dead in dead_nodes_dict:
        print(masks[f"df{dead[-1]}"].columns[dead_nodes_dict[dead]])
    
def evaluate_model_roc(model, test_loader: AnnLoader, device) -> tuple[np.array, np.array]:
    """
    Evaluate model with ROC-AUC
    """
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch.X.float().to(device)

            if type(batch.obs["AD_status"]) is pd.Series:
                labels = torch.tensor(batch.obs['AD_status'].values.astype(float)).float().reshape(-1, 1).to(device)
            else:
                labels = batch.obs['AD_status'].detach().clone().float().reshape(-1, 1).to(device)
            
            logits = model(inputs)
            # Apply sigmoid to get probabilities [0, 1]
            probs = torch.sigmoid(logits)
            
            # all_probs.extend(probs)
            # all_labels.extend(labels)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    # fetch probabilites and target labels
    probs, targets = np.array(all_probs).flatten(), np.array(all_labels).flatten()

    # Calculate AUC
    auc_score = roc_auc_score(targets, probs)

    return probs, targets, auc_score

def fetch_best_metrics(history:list) -> dict:
    """
    Best metrics from Training & Testing
    Args:
        history(list): list of train losses, train accuracies, test losses, test accuracies over epochs
    """
    best_metrics = {}

    # Fetch best values & indexes
    best_train_acc = max(history["train_acc"])
    best_train_acc_i = np.argmax(history["train_acc"])
    best_metrics.update({"best_train_acc": best_train_acc})

    best_test_acc = max(history["test_acc"])
    best_test_acc_i = np.argmax(history["test_acc"])
    best_metrics.update({"best_test_acc": best_test_acc})

    best_train_loss = min(history["train_loss"]) 
    best_train_loss_i = np.argmin(history["train_loss"])
    best_metrics.update({"best_train_loss": best_train_loss})

    best_test_loss = min(history["test_loss"]) 
    best_test_loss_i = np.argmin(history["test_loss"])
    best_metrics.update({"best_test_loss": best_test_loss})

    print(f"Best train Loss: {best_train_loss:.4f} found at epoch {best_train_loss_i} | Best train acc: {best_train_acc:.4f} found at epoch {best_train_acc_i} || "
                f"Best test Loss: {best_test_loss:.4f} found at epoch {best_test_loss_i} | Best test acc: {best_test_acc:.4f} found at epoch {best_test_acc_i}")
    
    return best_metrics


def run_cross_validation(
        adata, 
        in_features:int, 
        layers_list:list, 
        tensor_masks:list, 
        device, 
        metric: Union[str, Metric],
        lr=4e-3,
        weight_decay=0.123,
        batch_size=32,
        dropout=0.5,
        activation_fn=nn.Tanh(),
        k=5, 
        epochs=150,
        stop_metric: Union[str, Metric, None] = None,
        with_stop_scores: bool = False) -> tuple:
    """
    Cross validate BINN
    Args:
        adata(ad.Anndata): global concatenated anndata
        k(int): number of cross-val splits
        epochs(int): 
        metric: the metric the folds are scored by (what the tuning optimises)
        stop_metric: the metric that picks the epoch, e.g. 'log_loss' to stop before the
            outputs saturate at 0 and 1 while the tuning still optimises metric.
            None: metric picks the epoch as well
        with_stop_scores(bool): also return the per fold stop_metric at the chosen epoch

    Returns:
        Per fold scores in metric at a shared epoch, and the epoch (1-indexed, number of
        epochs to train); with with_stop_scores, the per fold stop_metric scores as well
    """
    metric = get_metric(metric)  # accept a name like 'roc_auc' as well as a Metric
    stop = get_metric(stop_metric) if stop_metric is not None else metric

    # Prepare indices and labels
    X_indices = np.arange(adata.n_obs)
    y_labels = adata.obs['AD_status'].values.astype(float)
    
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    curves = np.zeros((k, epochs))       # metric per fold and epoch
    stop_curves = np.zeros((k, epochs))  # stop_metric per fold and epoch

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_indices, y_labels)):     
        # Create subsets
        train_sub = adata[train_idx].copy()
        val_sub = adata[val_idx].copy()
        
        # Initialize fresh loaders
        train_loader = make_annloader(train_sub, batch_size=batch_size, shuffle=True)
        val_loader = make_annloader(val_sub, batch_size=batch_size, shuffle=False)
        
        # RE-INITIALIZE MODEL for each fold
        binn, criterion, optimizer, scheduler = create_model(
            in_features, 
            layers_list, 
            tensor_masks, 
            device, 
            lr=lr, 
            weight_decay=weight_decay, 
            dropout=dropout, 
            epochs=epochs,
            activation_fn=activation_fn
            )
        
        # Training Loop for this fold
        for epoch in range(epochs):
            bt.train_one_epoch(binn, train_loader, criterion, optimizer, device)
            scheduler.step()
            probs, targets, curves[fold, epoch] = evaluate_model(binn, val_loader, device, metric)
            stop_curves[fold, epoch] = stop(targets, probs) if stop is not metric else curves[fold, epoch]
            
    # the epoch is picked on the stop_metric curve; the folds are scored in metric at it
    best_epoch = stop.best_index(stop_curves.mean(axis=0))
    if with_stop_scores:
        return curves[:, best_epoch], best_epoch + 1, stop_curves[:, best_epoch]
    return curves[:, best_epoch], best_epoch + 1

def evaluate_model(model, test_loader, device, metric: Metric):
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch.X.float().to(device)

            if type(batch.obs["AD_status"]) is pd.Series:
                labels = torch.tensor(batch.obs['AD_status'].values.astype(float)).float().reshape(-1, 1).to(device)
            else:
                labels = batch.obs['AD_status'].detach().clone().float().reshape(-1, 1).to(device)
            
            logits = model(inputs)
            # Apply sigmoid to get probabilities [0, 1]
            probs = torch.sigmoid(logits)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    # fetch probabilites and target labels
    probs, targets = np.array(all_probs).flatten(), np.array(all_labels).flatten()

    return probs, targets, metric(targets, probs)


def auc_with_ci(y_true, y_prob, n_boot: int = 2000, seed: int = 0) -> dict:
    """ROC AUC with its 95% bootstrap interval (resampling subjects).

    A single AUC on a few dozen subjects can be far from the model's real performance:
    report the interval with it.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": len(y_true)}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) == 2:  # skip resamples with one class only
            boot.append(roc_auc_score(y_true[i], y_prob[i]))
    return {"auc": float(roc_auc_score(y_true, y_prob)),
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
            "n": int(len(y_true))}


def outer_fold_frame(val_adata, probs, targets, fold: int) -> pd.DataFrame:
    """One outer fold's predictions on its untouched validation subjects.

    The loader was made with shuffle=False, so rows follow val_adata.obs_names.
    """
    return pd.DataFrame({"subject": val_adata.obs_names.to_numpy(), "fold": fold,
                         "y_true": np.asarray(targets).astype(int), "y_prob": probs})


def nested_cv_result(outer_scores, oof: pd.DataFrame, eval_metric: str) -> dict:
    """What a nested CV estimates, for training.json: the headline numbers of a training.

    nested_cv_*  : the outer-fold scores in eval_metric (the metric the tuning optimised)
    nested_auc_* : ROC AUC per outer fold, whatever eval_metric was, so trainings tuned on
                   different metrics can be compared, and with the external cohorts
    oof_auc_*    : ROC AUC of all out-of-fold predictions pooled (every training subject
                   predicted once, by a model that never saw it), with a 95% bootstrap CI.
                   This is the estimate to report; the held-out test AUC is one small split.
    """
    outer_aucs = [float(roc_auc_score(g.y_true, g.y_prob)) if g.y_true.nunique() == 2
                  else float("nan") for _, g in oof.groupby("fold", sort=True)]
    pooled = auc_with_ci(oof.y_true, oof.y_prob)
    return {
        "eval_metric": eval_metric,
        "nested_cv_mean": float(np.mean(outer_scores)),
        "nested_cv_std": float(np.std(outer_scores)),
        "outer_scores": [float(s) for s in outer_scores],
        "nested_auc_mean": float(np.nanmean(outer_aucs)),
        "nested_auc_std": float(np.nanstd(outer_aucs)),
        "outer_aucs": outer_aucs,
        "oof_auc": pooled["auc"],
        "oof_auc_ci": [pooled["ci_low"], pooled["ci_high"]],
        "oof_n": pooled["n"],
    }


def test_result(y_true, y_prob) -> dict:
    """The held-out test AUC with its bootstrap CI: a single split, so a noisy number."""
    t = auc_with_ci(y_true, y_prob)
    return {"test_auc": t["auc"], "test_auc_ci": [t["ci_low"], t["ci_high"]], "test_n": t["n"]}


def print_estimates(result: dict) -> None:
    """Headline first: the nested CV estimate; the single held-out split after it."""
    ci = result.get("oof_auc_ci") or [float("nan")] * 2
    print(f"Nested CV AUC (estimate to report): {result['nested_auc_mean']:.3f} "
          f"± {result['nested_auc_std']:.3f} over {len(result['outer_aucs'])} outer folds; "
          f"pooled out-of-fold {result['oof_auc']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}], "
          f"n={result['oof_n']}")
    if result.get("eval_metric") != "roc_auc":
        print(f"Nested CV {result['eval_metric']} (tuning metric): "
              f"{result['nested_cv_mean']:.3f} ± {result['nested_cv_std']:.3f}")
    if "test_auc" in result:
        tci = result.get("test_auc_ci") or [float("nan")] * 2
        print(f"Held-out test AUC (one split, n={result.get('test_n')}): "
              f"{result['test_auc']:.3f} [{tci[0]:.2f}, {tci[1]:.2f}]")


def run_CV_nested(
    adata,
    in_features: int,
    layers_list: list,
    tensor_masks: list,
    device,
    eval_metric: str,
    batch_size: int = 32,
    activation_fn=nn.Tanh(),
    stop_metric: str | None = None,
    k_outer: int = 5,
    k_inner: int = 5,
    epochs: int = 150,
    n_trials: int = 30,
    save_path=None, 
    data_info='', 
    time=''
    ) -> tuple[np.ndarray, list[dict], pd.DataFrame]:
    """Nested CV. Returns the outer-fold scores (in eval_metric), the hyperparameters
    chosen per outer fold, and the out-of-fold predictions (subject, fold, y_true, y_prob):
    pass the last to nested_cv_result. stop_metric picks the number of epochs in the inner
    tuning (None: eval_metric does), see run_cross_validation."""

    metric = get_metric(eval_metric)

    y = adata.obs['AD_status'].values.astype(float)
    outer = StratifiedKFold(n_splits=k_outer, shuffle=True, random_state=0)
    outer_score, chosen, oof = [], [], []

    for fold, (tr, va) in enumerate(outer.split(np.zeros(len(y)), y)):
        outer_train, outer_val, = adata[tr].copy(), adata[va].copy()

        # INNER: tune hyperparams + epoch on outer_train only
        best = hyperparameter_tuning_optuna(
            outer_train, in_features, layers_list, tensor_masks, device, 
            metric=metric, batch_size=batch_size, activation_fn=activation_fn,
            k=k_inner, epochs=epochs, n_trials=n_trials, stop_metric=stop_metric
        )

        # refit a fresh model on all of outer train
        model, crit, opt, sched = create_model(
            in_features, layers_list, tensor_masks, device,
            lr=best['lr'], weight_decay=best['weight_decay'],
            dropout=best['dropout'], activation_fn=activation_fn,
            epochs=best['tune_total_epochs']
        )

        train_fixed_epochs(
            model, 
            make_annloader(outer_train, batch_size, shuffle=True),
            crit, opt, sched, device, n_epochs=best['epochs'],
            save_path=save_path, data_info=f'{data_info}_outer{fold}', time=time)

        # evaluate once on the untouched outer fold
        probs, targets, score = evaluate_model(
            model,
            make_annloader(outer_val, batch_size, shuffle=False),
            device, metric=metric)

        outer_score.append(score)
        chosen.append(best)
        oof.append(outer_fold_frame(outer_val, probs, targets, fold))
        print(f'Outer fold {fold+1}: score {eval_metric} = {score:.4f}, params={best}')

    print(f"Nested CV Score ({eval_metric}): {np.mean(outer_score):.4f} +/- {np.std(outer_score):.4f}")
    return np.array(outer_score), chosen, pd.concat(oof, ignore_index=True)


def hyperparameter_tuning_optuna(adata, 
                                in_features:int, 
                                layers_list:list, 
                                tensor_masks:list,
                                device,
                                metric: Union[str, Metric],
                                batch_size=32,
                                activation_fn=nn.Tanh(),
                                k=5, 
                                epochs=150,
                                n_trials=30,
                                stop_metric: Union[str, Metric, None] = None) -> dict:
    """
    Hyperparameter tune the BINN model in regard to learning rate, weight decay and dropout.
    Trials are ranked by metric; stop_metric (if given) picks each trial's number of epochs,
    see run_cross_validation
    """
    metric = get_metric(metric)
    stop = get_metric(stop_metric) if stop_metric is not None else None

    def objective(trial) -> float:
        hp = dict(
            lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
            dropout = trial.suggest_float("dropout", 0.1, 0.5, log=True)
        )

        fold_scores, best_epoch, stop_scores = run_cross_validation(
            adata, in_features, layers_list, tensor_masks, device, metric=metric,
            batch_size=batch_size, activation_fn=activation_fn, k=k, epochs=epochs,
            stop_metric=stop, with_stop_scores=True, **hp
        )

        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("stop_score", float(np.mean(stop_scores)))
        return float(np.mean(fold_scores))

    # Create the study and optimize!
    print("Starting Optuna Hyperparameter Search...")
    study = optuna.create_study(direction=metric.direction)

    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial

    stopped_by = (f" (epoch by {stop.name}: {best.user_attrs['stop_score']:.4f})"
                  if stop is not None else "")
    print(f"Best {metric.name}: {best.value:.4f} at epoch {best.user_attrs['best_epoch']}"
          f"{stopped_by}, params={best.params}")
    out = {**best.params,
           "epochs": best.user_attrs["best_epoch"],
           "tune_total_epochs": epochs,
           "metric": metric.name,
           "cv_score": best.value}
    if stop is not None:   # only then, so trainings without a stop metric log as before
        out.update(stop_metric=stop.name, cv_stop_score=best.user_attrs["stop_score"])
    return out

def save_test_results(model, test_loader, device, input_info, save_path: Path, time: str) -> pd.DataFrame:
    """
    Saves the testing results for visualization
    """
    model.eval()
    all_labels, all_probs = [], []

    with torch.no_grad():
            for batch in test_loader:
                inputs = batch.X.float().to(device)

                if type(batch.obs["AD_status"]) is pd.Series:
                    labels = torch.tensor(batch.obs['AD_status'].values.astype(float)).float().reshape(-1, 1).to(device)
                else:
                    labels = batch.obs['AD_status'].detach().clone().float().reshape(-1, 1).to(device)

                outputs = model(inputs)
                probs = torch.sigmoid(outputs)
                all_labels.extend(labels.cpu().numpy().flatten())
                all_probs.extend(probs.cpu().numpy().flatten())

    df_res = pd.DataFrame({'y_true': all_labels, 'y_prob': all_probs})
    
    f = f'{time}_binn_test_results_{input_info}.csv'
    df_res.to_csv(save_path / f, index=False)
    print(f"Saved: {f}")
    return df_res

def plot_loss_accuracy(history:dict, path:Path, data_info:str, time:str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # Loss plot
    axes[0].plot(history['train_loss'], label='Training Loss', color='royalblue', linewidth=2)
    axes[0].plot(history['test_loss'], label='Testing Loss', color='orange', linestyle='--', linewidth=2)
    axes[0].set_title('Loss', fontsize=14)
    axes[0].set_xlabel('Epochs', fontsize=12)
    axes[0].set_ylabel('Loss (BCE)', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Training Accuracy', color='green', linewidth=2)
    axes[1].plot(history['test_acc'], label='Testing Accuracy', color='red', linestyle='--', linewidth=2)
    axes[1].set_title('Accuracy', fontsize=14)
    axes[1].set_xlabel('Epochs', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle('BINN Training Diagnostics', fontsize=16)
    plt.tight_layout()
    fig.savefig(path / f'{time}_training_curves_{data_info}.png')
    plt.show()

def confusion_matrix_binn(df_res: pd.DataFrame, save_path: Path, data_info: str, time: str, normalize: str | None = 'true') -> None:
    """
    Confusion matrix plotting function for BINN.
    Each cell shows the raw count and, if normalize is set, the normalized value.
    """
    y_test = df_res["y_true"]
    # Convert probs to predictions
    df_res['y_pred'] = (df_res['y_prob'] > 0.5).astype(int)
    y_pred = df_res["y_pred"]

    cm_counts = confusion_matrix(y_test, y_pred)
    cm_plot = confusion_matrix(y_test, y_pred, normalize=normalize) if normalize else cm_counts

    cmd = ConfusionMatrixDisplay(cm_plot, display_labels=["Healthy", "AD"])
    cmd.plot(cmap=plt.get_cmap('Blues'), values_format='.2f' if normalize else 'd')

    # Overwrite each cell's text with "count\n(normalized)"
    if normalize:
        for i in range(cm_counts.shape[0]):
            for j in range(cm_counts.shape[1]):
                cmd.text_[i, j].set_text(f"{cm_counts[i, j]}\n({cm_plot[i, j]:.1%})")

    plt.title("Confusion Matrix (BINN)")
    plt.savefig(save_path / f'{time}_confusion_matrix_BINN_{data_info}.png', bbox_inches='tight')
    plt.show()
    plt.close()

def class_report(df_res: pd.DataFrame) -> str:
    """
    Calculates a classification report for the input data
    """
    y_test = df_res["y_true"]
    # Convert probs to predictions
    df_res['y_pred'] = (df_res['y_prob'] > 0.5).astype(int)
    y_pred = df_res["y_pred"]

    report =  classification_report(y_test, y_pred)
    print(f"Classification report for BINN: {report}")
    return report

def save_hyperparameters(params: dict, save_path: Path):
    with open(save_path, "w") as f:
        json.dump(params, f, indent=4)

def load_hyperparameters(load_path: Path, defaults: dict) -> dict:
    if not load_path.exists():
        return defaults
    with open(load_path) as f:
        return {**defaults, **json.load(f)}