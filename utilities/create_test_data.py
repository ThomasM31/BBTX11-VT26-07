import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import anndata as ad
from pathlib import Path
from bbtx import Project

# writes into the "simulated" location (see bbtx/locations.py), in the bbtx layout
project = Project.at("simulated")

def fake_gene():
    gene = []
    for i in range(5):
        i = np.random.randint(65,91)
        gene.append(chr(i))        
    return "".join(gene)

# list of genes
gene_names = pd.read_csv(Path(__file__).parent / "gene_names.csv")
fake_df = pd.DataFrame({'gene_ids': [fake_gene() for _ in range(100)]})
gene_names = pd.concat([gene_names, fake_df], ignore_index=True)

genes = gene_names.iloc[:, 0].tolist()

# SIZE SETTINGS (small enough for a laptop)
# Subjects with fewer than min_cells_per_subject cells (30 in preprocessing) are dropped,
# so CELLS_PER_SUBJECT should stay above that.
N_SUBJECTS = 80                 # patients per file
CELLS_PER_SUBJECT = (40, 80)    # min and max cells per patient
LABEL_PROBS = {"AD": 0.4, "NCI": 0.4, "MCIP": 0.2}

rng = np.random.default_rng(0)

# list of subjects: a random subset of the real (deidentified) subject ids
metadata = pd.read_csv(project.metadata / "individual_metadata_deidentified.tsv", sep="\t")
all_subject_ids = metadata.iloc[:, 0].dropna().unique().tolist()
subject_ids = rng.choice(all_subject_ids, size=min(N_SUBJECTS, len(all_subject_ids)), replace=False).tolist()

n_genes = len(genes)

# Updated metadata schema to include cognitive diagnosis, Braak stage, and CERAD score
obs_columns = [
    "subject",
    "msex",
    "age_death",
    "pmi",
    "race",
    "Pathologic_diagnosis_of_AD",
    "cogdx",
    "braaksc",
    "ceradsc"
]

def meta_for_label(label):
    """Subject metadata whose cogdx, braaksc and ceradsc give this label in
    preprocess.create_new_labels, so that no subject ends up 'unknown'."""
    if label == "AD":
        cogdx, braaksc, ceradsc = 4, rng.integers(4, 7), rng.integers(1, 3)
    elif label == "NCI":
        cogdx, braaksc, ceradsc = 1, rng.integers(0, 4), rng.integers(3, 5)
    else:  # MCIP
        cogdx, braaksc, ceradsc = 2, rng.integers(4, 7), rng.integers(1, 3)
    return {
        "msex": rng.choice([0, 1]),
        "age_death": rng.integers(65, 95),
        "pmi": round(rng.uniform(2.5, 12.0), 2),
        "race": rng.choice([1, 2]),
        "Pathologic_diagnosis_of_AD": "yes" if label == "AD" else "no",
        "cogdx": cogdx,
        "braaksc": braaksc,
        "ceradsc": ceradsc,
    }

# Pre-generate persistent metadata per subject ID (same subjects and labels in both files)
labels = rng.choice(list(LABEL_PROBS), size=len(subject_ids), p=list(LABEL_PROBS.values()))
subject_meta = {s: meta_for_label(l) for s, l in zip(subject_ids, labels)}
print(f"{len(subject_ids)} subjects:", pd.Series(labels).value_counts().to_dict())

def create_sample_obs(prefix):
    # each subject gets its own number of cells within CELLS_PER_SUBJECT
    cell_counts = rng.integers(CELLS_PER_SUBJECT[0], CELLS_PER_SUBJECT[1], size=len(subject_ids), endpoint=True)
    selected_subjects = np.repeat(subject_ids, cell_counts)
    n = len(selected_subjects)

    data = [{**subject_meta[s], "subject": s} for s in selected_subjects]
    df = pd.DataFrame(data, index=[f"{prefix}_cell_{i}" for i in range(n)])
    return df[obs_columns]

# Helper function to generate count matrices with simulated HVGs
def generate_counts_with_hvgs(n_cells, n_genes, hvg_fraction=0.10, base_lam=1.5):
    n_hvgs = int(n_genes * hvg_fraction)
    
    base_expression = np.random.gamma(shape=2.0, scale=base_lam / 2.0, size=n_genes)
    hvg_indices = np.random.choice(n_genes, size=n_hvgs, replace=False)
    
    counts = np.zeros((n_cells, n_genes), dtype=np.int32)
    
    non_hvg_indices = np.setdiff1d(np.arange(n_genes), hvg_indices)
    for g in non_hvg_indices:
        counts[:, g] = np.random.poisson(lam=base_expression[g], size=n_cells)
        
    for g in hvg_indices:
        cell_rates = np.random.gamma(shape=0.5, scale=base_expression[g] / 0.5, size=n_cells)
        counts[:, g] = np.random.poisson(lam=cell_rates)
        
    return csr_matrix(counts)

# Build obs first: the number of cells follows from the cells per subject
var = pd.DataFrame(index=genes)
obs1 = create_sample_obs("batch1")
obs2 = create_sample_obs("batch2")

# Generate sparse count matrices with HVGs included
X1 = generate_counts_with_hvgs(len(obs1), n_genes, hvg_fraction=0.10, base_lam=1.5)
X2 = generate_counts_with_hvgs(len(obs2), n_genes, hvg_fraction=0.10, base_lam=2.0)

adata1 = ad.AnnData(X=X1, obs=obs1, var=var)
adata2 = ad.AnnData(X=X2, obs=obs2, var=var)

print(adata1)

p = project.raw
p.mkdir(parents=True, exist_ok=True)
adata1.write_h5ad(p / "test1.h5ad")
adata2.write_h5ad(p / "test2.h5ad")

print(f'Simulated test data saved to {p}')