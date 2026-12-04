import umaps
import argparse
from pathlib import Path
import sys

from pathlib import Path
import anndata as ad
from bbtx import Project

def pipeline(
        to_include: list,
        proc_dir: Path,
        location: str | None
        ) -> None:
    # proc_dir is "<variant>/<params>[/<run_id>]"; without run_id the latest finished run
    project = Project.at(location, dataset="gse157827")
    run = project.find_run(*Path(proc_dir).parts)
    run.log_step("umaps", script=__file__)
    save_path = run.figures

    label = 'all'
    proc_dataset = ad.read_h5ad(run.processed / f'{label}.h5ad')
    print(proc_dataset)
    umaps.draw_umap(proc_dataset, label, save_path, 'processed', 'AD_status')
    
    label = 'GSE157827_merged'
    orig_dataset = ad.read_h5ad(project.raw / f'{label}.h5ad')
    print(orig_dataset)
    label = 'all'
    umaps.draw_umap(orig_dataset, label, save_path, 'original', 'AD_status')

    print('Pipeline completed')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Pre-process anndata objects and save as .h5ad"
    )

    # Positional argument: accepts one or more integers
    parser.add_argument(
        "to_include",
        type=int,        
        nargs='+',       
        help="indices to include: \n0=astro \n1=exc1 \n2=exc2 \n3=exc3 \n4=immune \n5=inhi \n6=oligo \n7=opcs \n8=vasc",
    )

    parser.add_argument(
        "proc_dir",
        type=Path,               
        help="the run to plot, as <variant>/<params>[/<run_id>], e.g. full_pipeline/mg_200_mc_200_mhvg1000 "
             "(latest finished run if run_id is left out)",
    )

    # Optional argument
    parser.add_argument(
        "--location",
        default=None,
        help="Data location: a name from bbtx/locations.py (e.g. workstation, workstation_user) "
             "or a directory. Default: the BBTX_LOCATION / BBTX_DATA_ROOT environment variable."
    )

    args = parser.parse_args()

    to_include = args.to_include
    proc_dir = args.proc_dir
    location = args.location

    pipeline(
        to_include,
        proc_dir,
        location
        )