from binn import data_handling as dh
import torch
import torch.nn as nn
import pickle
import argparse
from datetime import datetime as dt

from shap_analysis.shap_utilities import rebuild_tensors, gene_level_shap, layerwise_shap

from bbtx import Project

ACTIVATION_FN = nn.Tanh()  # must match the activation the training used

def pipeline(training, 
             cell_type:str
             ):
    """
    Performs the full shap_pipeline(), including 
    """
    run = training.run
    date = training.settings["started_as"]  # time stamp in the training's file names
    data_info = f'{cell_type}_{run.params}'
    dataset = training.run.info['dataset']

    training.log_step('layerwise_shap', script=__file__, cell_type=cell_type, started_as=date)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Reading masks for {cell_type}...")
    mask_paths = [run.masks / f"{cell_type}_train_preprocessed_layer_{n}_mask.csv" for n in range(5)]
    masks = dh.read_masks(mask_paths)

    genes = list(masks['df0'].index)
    if genes != sorted(genes):
        # pad_align_data sorts the input genes, while mask rows keep their file order
        print("WARNING: layer 0 mask genes are not sorted alphabetically; input columns "
                "and mask rows may not refer to the same genes.")

    print("Rebuilding input tensors...")
    X_train_tensor, X_test_tensor = rebuild_tensors(run, cell_type, masks)
    X_train_tensor, X_test_tensor = X_train_tensor.to(device), X_test_tensor.to(device)

    print("Recreating BINN architecture...")
    _, in_features, layers_list, tensor_masks = dh.compute_features(masks, device)
    # lr / weight decay / dropout do not affect the eval-mode forward pass,
    # but use the trained values when they were logged
    hp = training.results_by().get(cell_type, {})
    model, _, _, _ = dh.create_model(in_features, layers_list, tensor_masks, device,
                                        lr=hp.get('hp_lr', 1e-3),
                                        weight_decay=hp.get('hp_weight_decay', 0.0),
                                        dropout=hp.get('hp_dropout', 0.0),
                                        activation_fn=ACTIVATION_FN)

    model_file = training.models / f"{date}_final_model_{data_info}.pt"
    
    print(f"Loading weights from {model_file.name}...")
    checkpoint = torch.load(model_file, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # disables dropout for SHAP

    gene_names = masks['df0'].index.tolist()
    shap_explanation = gene_level_shap(model, X_train_tensor, X_test_tensor, gene_names, training, dataset, date, cell_type)

    # Save the shap explanation object
    shap_filename = training.shap / f"shap_explanation_{cell_type}.pkl"
    with open(shap_filename, 'wb') as f:
        pickle.dump(shap_explanation, f)
    
    print("Creating layered SHAP...")
    shap_df = layerwise_shap(model, X_train_tensor, X_test_tensor, masks, device)
    shap_filename = training.shap / f"shap_explanation_layered_{cell_type}.pkl"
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