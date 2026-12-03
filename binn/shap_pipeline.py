from binn import data_handling as dh
from binn import custom_train_test_split as ctts
from binn import shap_explainer
import torch
import torch.nn as nn
import pandas as pd
import anndata as ad
import pickle
from pathlib import Path
import argparse
from datetime import datetime as dt

from bbtx import Project

# PATHS (data location from the BBTX_LOCATION / BBTX_DATA_ROOT environment variable)
RUN_PARAMS = 'mg_200_mc_200_mhvg1000'
RUN_ID = None  # None = latest finished run; or e.g. '261202_153000_isabell'
# train / test data
tt_run = Project.at().find_run('full_pipeline', RUN_PARAMS, RUN_ID)
tt_data_path = tt_run.processed
mask_path = tt_run.masks

# generalizability data (latest finished run)
gen_run = Project.at(dataset='gse157827').find_run('full_pipeline', RUN_PARAMS)
gen_data_path = gen_run.processed

# GLOBALS
MASK_PATHS = [mask_path / f"oligo_exc3_exc2_vasc_immune_astro_inhi_opcs_exc1_layer_{i}_mask.csv" 
            for i in range(5)]
LR = 5e-4
WEIGHT_DECAY = 0.3
DROPOUT = 1.699e-1
BATCH_SIZE = 32
ACTIVATION_FN = nn.Tanh()


def pipeline(date: str, 
             m_paths=MASK_PATHS
             ):
    """
    Performs the full shap_pipeline(), including 
    """
    args = dict(locals())  # this function's arguments
    tt_run.log_step('shap', script=__file__, **args)
    print("Starting pipeline...")
    print("Fetching device...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Reading masks & model files...")
    masks = dh.read_masks(m_paths)
    
    model_file        = tt_run.binn_models / f"binn_model_{date}.pth"
    train_tensor_file = tt_run.binn_models / f"X_train_tensor_{date}.pt"
    test_tensor_file  = tt_run.binn_models / f"X_test_tensor_{date}.pt"
    gen_tensor_file   = tt_run.binn_models / f"X_gen_tensor_{date}.pt"

    print("Loading tensors...")
    X_train_tensor = torch.load(train_tensor_file).to(device)
    X_test_tensor  = torch.load(test_tensor_file).to(device)
    X_gen_tensor   = torch.load(gen_tensor_file).to(device)

    # Recreate the architecture 
    print("Computing BINN features...")
    mask_matrix_list, in_features, layers_list, tensor_masks = dh.compute_features(masks, device)

    model, criterion, optimizer, scheduler = dh.create_model(in_features, layers_list, tensor_masks, 
                                                             device, lr=LR, weight_decay=WEIGHT_DECAY,
                                                             dropout=DROPOUT, activation_fn=ACTIVATION_FN)

    # Load the model weights
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval() # Set to evaluation mode for SHAP

    print("Runnning shap for ROSMAP data set & generalizability data set")
    gene_names = masks['df0'].index.tolist()
    shap_explanation = shap_explainer.perform_shap(model, X_train_tensor, X_test_tensor, gene_names, tt_run.shap_results, 'ROSMAP', date)

    shap_explanation = shap_explainer.perform_shap(model, X_train_tensor, X_gen_tensor, gene_names, tt_run.shap_results, 'gen', date)

    # Save the shap explanation object
    shap_filename = tt_run.shap_results / f"shap_explanation_{date}.pkl"
    with open(shap_filename, 'wb') as f:
        pickle.dump(shap_explanation, f)
    
    print("Creating layered SHAP...")
    shap_df = shap_explainer.layerwise_shap(model, X_train_tensor, X_test_tensor, masks, device)
    shap_filename = tt_run.shap_results / f"shap_explanation_layered_{date}.pkl"
    with open(shap_filename, 'wb') as f:
        pickle.dump(shap_df, f)

    print("Pipeline completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run annData objects through BINN pipeline")

    parser.add_argument(
        "date", 
        type=str,
        help="format YYMMDD_HHMM"
    )

    # Optional argument tune_hyperparameters
    parser.add_argument(
        "--tune_hyperparameters", 
        type=bool,
        default=False,
        help="Tune hyperparameters or not, takes some time"
    )

    # Optional argument epochs
    parser.add_argument(
        "--epochs", 
        type=int,
        default=250,
        help="Amount of epochs to run network for"
    )

    args = parser.parse_args()

    # Call pipeline with terminal arguments
    pipeline(date=args.date)