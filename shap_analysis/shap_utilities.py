from pathlib import Path
from datetime import datetime as dt
import logging

import anndata as ad
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import shap

from binn import data_handling as dh

def rebuild_tensors(training, cell_type: str, masks: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Recreates the train/test input tensors exactly as the CV pipelines fed them to the BINN:
    preprocessed h5ad -> patient-level rollup -> subset to mask genes -> pad + sort genes.
    All steps are deterministic, so this gives the same inputs as during training.
    """
    # the training's own data (HVG selection inside CV), else its run's
    train_adata = ad.read_h5ad(training.processed_file(cell_type, 'train'))
    test_adata = ad.read_h5ad(training.processed_file(cell_type, 'test'))

    datasets = {'test': test_adata, 'train': train_adata}
    if 'n_obs_aggregated' in train_adata.obs:
        patient_datasets = dh.rollup_to_patient_level(datasets)
    else:
        patient_datasets = datasets  # a training's own data is already per patient
    datasets_aligned = dh.subset_genes(patient_datasets, masks['df0'])
    datasets_padded = dh.pad_align_data(datasets_aligned, masks['df0'])

    def to_tensor(adata):
        X = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
        return torch.tensor(X, dtype=torch.float32)

    return to_tensor(datasets_padded['train']), to_tensor(datasets_padded['test'])


def gene_level_shap(
        model: nn.Module, 
        X_train_tensor: torch.Tensor, 
        X_test_tensor: torch.Tensor,
        gene_names: list[str],
        training,
        dataset,
        date,
        cell_type: str
        ) -> shap.Explanation:
    
    device = next(model.parameters()).device
    
    model.eval()

    # Create the background dataset 
    background = X_train_tensor.to(device)

    # Select target patients to explain
    test_patients = X_test_tensor.to(device)
    
    print("Initializing explainer and calculating SHAP values...")
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(test_patients)

    print(f"SHAP values: {shap_values}")

    # inspect the format
    print("\nformat inspection:")

    if isinstance(shap_values, list):
        print("SHAP returned a list (one array per class). Taking the positive class.")
        shap_matrix = shap_values[1]
    else:
        print("SHAP returned a single numpy array.")
        shap_matrix = shap_values

    # Ensure it's a numpy array and on CPU
    if torch.is_tensor(shap_matrix):
        shap_matrix = shap_matrix.cpu().numpy()
    shap_matrix = np.squeeze(shap_matrix) 

    print(f"Shape of the SHAP Matrix: {shap_matrix.shape} -> (Patients, Genes)")

    patient_0_shaps = shap_matrix[0]
    patient_0_genes = test_patients[0].detach().cpu().numpy()

    df = pd.DataFrame({
        'Gene_Name': gene_names,
        'Raw_Gene_Expression': patient_0_genes,
        'SHAP_Impact': patient_0_shaps  
    })

    # Sort by absolute impact to find the top drivers
    df['Absolute_Impact'] = df['SHAP_Impact'].abs()
    df_sorted = df.sort_values(by='Absolute_Impact', ascending=False).drop(columns=['Absolute_Impact'])

    print("\nTop 5 Driving Genes for Patient 0:")
    print(df_sorted.head())

    print("\nGENERATING PLOTS...")

    # Baseline = mean model output over the background set.
    # (GradientExplainer does not provide expected_value, so compute it once here
    # and use the same value for the Explanation and the saved file.)
    with torch.no_grad():
        base_value = model(background).mean(dim=0).cpu().numpy()
    base_value = float(np.ravel(base_value)[0])  # use [1] if you explain class 1 of a multi-output model

    # Build the SHAP explanation object manually
    shap_explanation = shap.Explanation(
        values=shap_matrix,
        base_values=base_value,
        data=test_patients.cpu().numpy(),
        feature_names=gene_names
    )

    np.save(training.shap / f'base_value_{cell_type}.npy', base_value)

    # Save rawdata for figures:
    # E.g. the SHAP-matrix (importance for each gene per patient)
    shap_df = pd.DataFrame(shap_matrix, columns=gene_names)
    shap_df.to_csv(training.shap / f'real_shap_values_{cell_type}.csv', index=False)
    raw_expr_df = pd.DataFrame(test_patients.cpu().numpy(), columns=gene_names)
    raw_expr_df.to_csv(training.shap / f'real_expression_values_{cell_type}.csv', index=False)
    
    print(f"Data saved to CSV in: {training.shap}")

    return shap_explanation


def layerwise_shap(model, X_train_tensor, X_test_tensor, masks, device):
    """Activation x gradient attribution of every BINN node, one row per mask edge.

    Columns (see bbtx.shap_flow):
        SHAP_Weight      mean over patients of a_i * d out / d a_i (signed; the node's
                         direction, repeated on each of its edges)
        Node_Importance  mean over patients of |a_i * d out / d a_i|
        Edge_Importance  mean over patients of |a_i * W_ji * d out / d z_j|, z_j the
                         target's pre-activation. Per patient the signed edge terms of a
                         node add up to its a_i * d out / d a_i, so this is the part of
                         the node's attribution that goes through the edge.
    """
    model.eval()
    all_edges = []

    # 1. Keep the whole chain connected
    current_x = X_test_tensor.clone().detach().to(device).requires_grad_(True)

    activations = []   # input of each layer (layer 0 = genes)
    pre_acts = []      # each layer's linear output z
    weights = []       # each layer's masked weight, (targets, sources)

    # 2. Forward Pass WITHOUT detaching
    for i, layer in enumerate(model.model_layers):
        current_x.retain_grad()
        activations.append(current_x)

        mask = getattr(model, f'mask_{i}')
        masked_weight = layer.weight * (mask.t() if mask.shape != layer.weight.shape else mask)
        weights.append(masked_weight.detach())

        # Compute next layer
        current_x = F.linear(current_x, masked_weight, layer.bias)
        current_x.retain_grad()
        pre_acts.append(current_x)

        if i < len(model.model_layers) - 1:
            current_x = model.layer_norms[i](current_x)
            current_x = model.activation_fn(current_x)
            current_x = model.dropout(current_x)

    # 3. Backward Pass
    model.zero_grad()
    current_x.sum().backward()

    # 4. Importance Calculation
    for i in range(len(masks)):
        current_mask = masks[f'df{i}']
        sources = current_mask.index.tolist()
        targets = current_mask.columns.tolist()

        act, z = activations[i], pre_acts[i]
        if act.grad is None or z.grad is None:
            logging.warning(f"No gradients for layer {i}!")
            signed = node_abs = np.zeros(len(sources))
            edge_abs = np.zeros((len(sources), len(targets)))
        else:
            contrib = (act * act.grad).detach()
            signed = contrib.mean(dim=0).cpu().numpy()
            node_abs = contrib.abs().mean(dim=0).cpu().numpy()
            # mean_p |a_pi W_ji g_pj| = |W_ji| * mean_p |a_pi| |g_pj|
            a_g = act.detach().abs().t() @ z.grad.detach().abs() / act.shape[0]  # (sources, targets)
            edge_abs = (weights[i].abs().t() * a_g).cpu().numpy()

        # Map to Sankey DataFrame: the edges of the adjacency mask
        rows, cols = np.nonzero(current_mask.to_numpy() != 0)
        all_edges.append(pd.DataFrame({
            'Source': np.asarray(sources, dtype=object)[rows],
            'Target': np.asarray(targets, dtype=object)[cols],
            'SHAP_Weight': signed[rows].astype(float),
            'Node_Importance': node_abs[rows].astype(float),
            'Edge_Importance': edge_abs[rows, cols].astype(float),
            'Source_Layer': i,
            'Target_Layer': i + 1,
        }))

    return pd.concat(all_edges, ignore_index=True)

def plot_gene_level_shap(training, cell_type:str):
    shap_df = pd.read_csv(training.shap / f'real_shap_values_{cell_type}.csv')
    raw_expr_df = pd.read_csv(training.shap / f'real_expression_values_{cell_type}.csv')

    alphabetical_genes = sorted(shap_df.columns.tolist())

    shap_df_sorted = shap_df[alphabetical_genes]
    raw_expr_sorted = raw_expr_df[alphabetical_genes]

    base_value = float(np.load(training.shap / f'base_value_{cell_type}.npy'))

    # Rebuild the object with alphabetical order
    shap_explanation_sorted = shap.Explanation(
        values=shap_df_sorted.values,
        base_values=base_value, # Ensure this is the scalar or array you calculated/saved
        data=raw_expr_sorted.values,
        feature_names=alphabetical_genes
    )

    # generate the plots
    print("Displaying Beeswarm Plot...")
    shap.plots.beeswarm(shap_explanation_sorted, show=False, max_display=11)
    plt.savefig(training.figures / f'beeswarm_{cell_type}.png', bbox_inches='tight')
    plt.close()

    for i in list(range(3)):
        print(f"Displaying Waterfall Plot for Patient {i}...")
        shap.plots.waterfall(shap_explanation_sorted[i], show=False, max_display=11)
        plt.savefig(training.figures / f'waterfall_{cell_type}_{i}.png', bbox_inches='tight')
        plt.close()

    print("Displaying Violin Plot...")
    shap.plots.violin(shap_explanation_sorted, show=False, max_display=11)
    plt.savefig(training.figures / f'violin_plot_{cell_type}.png', bbox_inches='tight')
    plt.close()