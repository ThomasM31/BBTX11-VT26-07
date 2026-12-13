"""SHAP analysis of a BINN training: gene-level and layer-wise SHAP per cell type.

From the repository root::

    python -m shap_analysis.shap_pipeline                      # latest finished BINN training
    python -m shap_analysis.shap_pipeline --training 261202_153000_isabell_CV
    python -m shap_analysis.shap_pipeline --training ... --cell-types Mic_combined Ast_combined
    python -m shap_analysis.shap_pipeline --location workstation

Results go to the training's ``shap/`` folder. Plots are made separately
(run_shap_pipeline.ipynb).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for binn / shap_analysis

from binn import data_handling as dh
import torch
import torch.nn as nn
import pickle
import argparse

from shap_analysis.shap_utilities import rebuild_tensors, gene_level_shap, layerwise_shap

from bbtx import Project

ACTIVATION_FN = nn.Tanh()  # must match the activation the training used

def pipeline(training, 
             cell_type:str
             ):
    """
    Performs the full shap_pipeline(), including 
    """
    date = training.settings["started_as"]  # time stamp in the training's file names
    dataset = training.run.info['dataset']

    training.log_step('layerwise_shap', script=__file__, cell_type=cell_type, started_as=date)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Reading masks for {cell_type}...")
    # the training's own masks (HVG selection inside CV), else its run's
    masks = dh.read_masks(training.mask_files(cell_type))

    genes = list(masks['df0'].index)
    if genes != sorted(genes):
        # pad_align_data sorts the input genes, while mask rows keep their file order
        print("WARNING: layer 0 mask genes are not sorted alphabetically; input columns "
                "and mask rows may not refer to the same genes.")

    print("Rebuilding input tensors...")
    X_train_tensor, X_test_tensor = rebuild_tensors(training, cell_type, masks)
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

    model_file = training.model_file(cell_type)
    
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
    parser = argparse.ArgumentParser(
        description="Compute gene-level and layer-wise SHAP for a BINN training")
    parser.add_argument("--training", metavar="TRAINING_ID", default=None,
                        help="the training to analyse; its run is found from the id "
                             "(default: latest finished BINN training on any run)")
    parser.add_argument("--cell-types", nargs="+", metavar="CELL_TYPE", default=None,
                        help="cell types to analyse (default: all in the training's settings)")
    parser.add_argument("--location", default=None,
                        help="name from bbtx/locations.py or a path "
                             "(default: BBTX_LOCATION / BBTX_DATA_ROOT)")
    parser.add_argument("--dataset", default="rosmap", help="dataset of the training")
    args = parser.parse_args()

    training = Project.at(args.location, args.dataset).find_training("binn", args.training)
    print(training)

    trained = training.settings.get("cell_types") or []
    cell_types = args.cell_types or trained
    if not cell_types:
        parser.error("the training records no cell types; give them with --cell-types")
    unknown = [c for c in cell_types if trained and c not in trained]
    if unknown:
        parser.error(f"not in this training: {', '.join(unknown)} "
                     f"(it has: {', '.join(trained)})")

    for cell_type in cell_types:
        pipeline(training, cell_type)
