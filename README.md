# Biologically Informed Neural Network (BINN)
Classifying Cellular States from Gene Expression with Interpretable Machine Learning

Nu kör vi!


## Setup
Each clone of the repo gets its own virtual environment, with the project's helper
package `bbtx` installed into it in editable mode (from the repo root):
```
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
One environment per clone matters: `bbtx` records the git commit of the clone it was
installed from, so it must be the clone whose code you run. For Jupyter, pick this
environment's kernel.

### Where the data is
The data root is picked by a *location*. The named locations live in
[bbtx/locations.py](bbtx/locations.py), the only file with machine-specific paths:

| Location           | Data root                                   |
|--------------------|---------------------------------------------|
| `workstation`      | `<mount>/workspaces/shared`                 |
| `workstation_user` | `<mount>/workspaces/<user>`                 |
| `simulated`        | `simulated/` in the repo (small test data)  |

The location is chosen in this order:
1. In code: `Project.at("workstation")`, or a directory path. Scripts take `--location <name or dir>`.
2. The `BBTX_DATA_ROOT` environment variable (a directory path).
3. The `BBTX_LOCATION` environment variable (a name from the table).

Normally you set one of the environment variables once, e.g. in `~/.bashrc`, and
never pass a location in code:
```
export BBTX_LOCATION=workstation          # shared data
# or: export BBTX_DATA_ROOT=/some/data/dir
```
The notebooks currently say `Project.at("workstation_user")`. Change that to
`Project.at()` to use your environment variable instead. A Jupyter kernel only
sees environment variables that were set before Jupyter started.

## File management
Everything lives under the data root, laid out the same way on every machine:
```
<root>/
  reactome/                         Reactome assets, shared by all datasets
  datasets/<dataset>/               rosmap (train/test), gse157827 (generalisability)
    raw/                            converted .h5ad input
    metadata/                       subject metadata
    interim/                        intermediates shared by runs (expr_counts, hvg_lists, ...)
    figures/                        figures spanning several runs
    legacy/                         old outputs that couldn't be tied to one run
    runs/<variant>/<params>/<run_id>/
      run.json                      who, when, which commit, settings, note, later steps
      provenance/                   uncommitted code changes (git diff) per step
      stratified/ processed/ masks/ figures/
      trainings/<training_id>/      one model training (BINN, SVM) on this run's data
        training.json               who, when, which commit, settings, note, results
        provenance/
        models/ results/ shap/ figures/
        generalization/<dataset>/<evaluation_id>/   this model tested on another cohort
```
- **variant:** the preprocessing pipeline, e.g. `full_pipeline`, `danish` or `hvg_non_pseudo`.
- **params:** the settings string, e.g. `mg_200_mc_200_mhvg1000`.
- **run_id** and **training_id:** `<YYMMDD_HHMMSS>_<user>`, e.g. `261202_153000_isabell`.

More details are at the top of [bbtx/paths.py](bbtx/paths.py).

### Runs
**Preprocessing starts a new run every time.** Each run gets a new timestamped
folder, so nothing is overwritten, even when the same settings are run twice or by
two people at once. In [preprocess_full.ipynb](preprocessing/preprocess_full.ipynb):
- **`NOTE`:** describe what is different about this run, e.g. `"mito threshold 10"`.
- **`LABEL`** (optional): added to the folder name, `<YYMMDD_HHMMSS>_<user>_<LABEL>`,
  to make the run easy to find. Set it here, not by renaming the folder afterwards:
  cohort runs made for this run and evaluations name it by its folder.
- **Last cell, `run.finish()`:** marks the run as finished. Only finished runs are
  picked up by the later steps, so a half-done run is never used by mistake.

**Later steps build on a run.** Masks, trainings and plots work on an existing
preprocessing run:
- **Which run:** they use the latest *finished* run with the notebook's variant and
  `RUN_PARAMS`. To pick a specific one, set `RUN_ID = "261202_153000_isabell"` in the
  notebook. The id alone is enough: `RUN_PARAMS` is then ignored, and the run's own
  params (`run.params`) are used in file names. A run of another variant is refused.
- **Steps on a training** (SHAP, generalisability) only need `TRAINING_ID`: its run is
  found from it. `None` takes the latest finished BINN training on any run.
- **Steps such as masks and UMAPs** write into the run's folder and add a step
  entry, with an optional note, to its `run.json`. In
  [maskcreator.ipynb](pathways/maskcreator.ipynb), set `NOTE`.

### Trainings
**Every training gets its own folder** inside the run it trains on:
`trainings/<YYMMDD_HHMMSS>_<user>/`. Training several models on the same
preprocessed data and masks never mixes or overwrites their files. In
binn pipelines:
- **`NOTE`:** what is different about this training, e.g. `"dropout 0.5"`.
- **`training.json`** records the settings (epochs, learning rate, cell types...),
  the note, the date, the user and the code version, like `run.json` does.
- **Results:** each cell type's test and CV scores are added as a `result` step.
- **`training.finish()`** at the end marks the training as finished. Later steps,
  such as SHAP, use the latest finished training unless given a training id.
- **Trainings that select their own genes** (HVG selection inside CV,
  [binn_pipeline_nestedCV_noHVG.ipynb](binn/binn_pipeline_nestedCV_noHVG.ipynb)) save
  their masks and preprocessed data in their own `masks/` and `processed/`, since
  these depend on the training's settings (`N_HVGS`, `N_LAYERS`). The other trainings
  use their run's. `training.mask_files(cell_type)`, `training.processed_file(cell_type,
  split)` and `training.model_file(cell_type)` find the right files either way; SHAP and
  the generalisability notebooks use them. Older HVG-selection trainings still have
  theirs in the run, where the last training on that run wrote them.

### Generalisability (other cohorts)
A BINN trained on ROSMAP is tested on another cohort (GSE157827) in three steps. The
first is done once per cohort, the other two for each training:

0. **[annotate_generalize.ipynb](preprocessing/annotate_generalize.ipynb)**: the cohort
   is not annotated by cell type, so its cells are labelled by transfer from ROSMAP
   (CellTypist, [annotate.py](preprocessing/annotate.py)). It writes one raw file per
   cell type to `datasets/gse157827/raw/`, named like the ROSMAP ones
   (`Ast_combined.h5ad`, `Inh_Exc_combined.h5ad`, `all_cells_combined.h5ad`, ...).
   `all_cells_combined` holds only cells assigned a ROSMAP cell type, so endothelial
   cells (not in the ROSMAP data) and ambiguous cells are left out. The annotation itself
   (labels per cell, model, marker dotplots) is a run in
   `datasets/gse157827/runs/annotation/default/`, and every file names that run in
   `uns['annotation']`. It refuses to replace existing files unless `OVERWRITE = True`.
1. **[preprocess_generalize.ipynb](preprocessing/preprocess_generalize.ipynb)** preprocesses the
   cohort *for the genes of one ROSMAP model*. It starts a run in
   `datasets/gse157827/runs/generalize_<variant>/<params>/`, named after the ROSMAP
   run's variant and params (e.g. `generalize_pseudo_non_hvg/mg_200_mc_200/`). Its
   `run.json` records under `based_on` what it was made for.
   - **Genes:** instead of selecting new HVGs, it uses the genes the model was trained
     on. They include every gene in the BINN's first layer.
     - **Most trainings:** the columns of the run's
       `<CELL_TYPE>_train_preprocessed.h5ad`. They are shared by every training on that
       run, so `based_on` is the run.
     - **HVG selection inside CV:** the HVGs that training chose
       (`models/<started_as>_hvgs_<data_info>.csv`), so `based_on` is that training.
       Set `TRAINING_ID` to pick it.
   - **Missing genes:** genes the cohort lacks are set to 0, the average after
     standardization. `processed/<CELL_TYPE>_genes.csv` lists which genes were found.
   - **Cell types:** every cell type the training has a model for (or `CELL_TYPES`),
     each from its file in `raw/`. `run.json` records which annotation run made them.
     `min_cells_per_subject` applies per cell type, so a rare type can have fewer subjects.
   - **Standardization** (`SCALE_WITH`), after normalization and log1p:
     - `"cohort"` (default): on the cohort's own subjects.
     - `"training"`: with the mean and sd per gene of the ROSMAP data the model was
       trained on, as its ROSMAP test set was. They come from `training.scaler_file(cell_type)`:
       the run's `processed/<CELL_TYPE>_scaler.csv` (written by `preprocess_full.ipynb`), or
       for HVG selection inside CV the training's `models/<started_as>_scaler_<data_info>.csv`.
       Older runs and trainings have no such file: `preprocess.training_scaler` then rebuilds
       it from the run's train file (its unscaled `mean` layer) or takes it from the
       training's `*_artifacts_*.joblib`.

     `run.json` records the choice under `scale_with`. To compare the two for one training,
     make a cohort run of each and evaluate the training on both (`SCALE_WITH` in
     `binn_generalize.ipynb` picks the latest run of a kind). The report then shows each
     scaling as its own cohort (`gse157827 · scaled on itself`, `gse157827 · scaled with
     training data`): columns, ROC curves and probability plots side by side.
2. **[binn_generalize.ipynb](binn/binn_generalize.ipynb)** tests the training on it.
   This works for every training notebook: CV, nested CV, and nested CV with HVG
   selection. Its results go into the training itself, next to the ROSMAP
   test results:
   ```
   trainings/<training_id>/generalization/gse157827/<evaluation_id>/
     evaluation.json       which cohort run, settings, note, results (per cell type)
     results/ figures/ shap/
   ```
   It also adds an `evaluation` step to `training.json` and to the cohort run's `run.json`.

`find_run(..., based_on=training)` picks cohort runs made for that training, or for
its run. `based_on=run` picks only those made for the run itself. An evaluation
refuses a cohort run that was made for anything else, since its genes would not
match the model.

### Running several trainings in one go (training → generalisation → SHAP)
[pipeline/run_pipeline.py](pipeline/run_pipeline.py) runs the notebooks without opening
them, for every training listed in a *plan*, e.g.
[pipeline/hvg_accuracy.json](pipeline/hvg_accuracy.json) (500 and 1000 HVGs, accuracy,
with and without `STOP_METRIC = "log_loss"`). For each training, one after another:
1. **train:** [binn_pipeline_nestedCV_noHVG.ipynb](binn/binn_pipeline_nestedCV_noHVG.ipynb)
   with the training's `params` (and `training_defaults`) set in the notebook.
2. **generalize:** for each dataset in `generalization.datasets` and each `scale_with`
   (`"cohort"`, `"training"`): [preprocess_generalize.ipynb](preprocessing/preprocess_generalize.ipynb)
   makes a cohort run for this training, then [binn_generalize.ipynb](binn/binn_generalize.ipynb)
   evaluates the training on exactly that run. Each cohort must be annotated first
   (`raw/all_cells_combined.h5ad` etc.); this is checked before anything starts.
3. **shap:** SHAP (`shap_analysis.shap_pipeline`), beeswarm/violin plots and the top-n
   Sankey, per cell type. The FYN / process Sankeys of `run_shap_pipeline.ipynb` are not made.

```
python pipeline/run_pipeline.py pipeline/hvg_accuracy.json --dry-run    # check the plan, list the steps
nohup python pipeline/run_pipeline.py pipeline/hvg_accuracy.json > hvg_accuracy.log 2>&1 &
```
- **The notebooks are run as they are in the repo,** each in a fresh kernel. Only the
  lines that set the plan's parameters (`NAME = ...` at the start of a line, which must
  be there exactly once) and the `project = Project.at(...)` line are replaced. So
  changing a default in a notebook changes it for the pipeline too. Any such parameter
  can go in a plan, e.g. `"MAX_EPOCHS": 100` or `"cell_types": [...]` in `training_defaults`.
- **One data root** for every step: `--location`, else the plan's `"location"`
  (`"workstation"`, the shared folder, in `hvg_accuracy.json`), else `BBTX_DATA_ROOT` /
  `BBTX_LOCATION`. The notebooks' own `Project.at(...)` is replaced by it.
- **The ROSMAP run** is the latest finished `rosmap_run` (or its `run_id`), chosen once
  at the start, so all trainings use the same one.
- **Records:** `<data root>/pipelines/<pipeline_id>/state.json` holds the plan and each
  step's status and the training, cohort run and evaluation ids it made; `logs/` the
  executed notebooks with their outputs. Trainings, cohort runs and evaluations get the
  pipeline id in their note.
- **Resuming:** `python pipeline/run_pipeline.py pipeline/hvg_accuracy.json --resume <pipeline_id>`
  (the plan file gives the location; the command is printed when the pipeline starts). Finished steps
  are skipped. A stopped training is continued (`RESUME_TRAINING_ID`), also after the
  process was killed. A stopped cohort run or evaluation is made again. The plan saved
  in `state.json` is used, not the file.
- **Failures:** the pipeline stops at the first failed step; `--keep-going` goes on with
  the steps that don't depend on it. `--only generalize shap` and `--trainings KEY ...`
  run part of a plan. To run generalisation and SHAP on an existing training, give
  `"training_id"` in its plan entry instead of `params`.
- **The report:** at the end, also after a failed step, it makes an HTML report with
  `python -m bbtx.report` of the plan's finished trainings (metrics, generalisation with
  both scalings, SHAP): `<data root>/pipelines/<pipeline_id>/report.html`. Its summary
  box gives the plan's `note` and lists any steps that are not done. In the plan,
  `report` sets the `title` and extra `args` for `bbtx.report` (e.g. `["--no-figures"]`),
  or `"enabled": false`; `--no-report` skips it for one call. Resuming a finished
  pipeline makes the report again.

### Failed runs and trainings
A run or training that stops before `finish()` stays unfinished, so later steps
never use it. To also record *why* it stopped, put the work inside
`with run.recording():` or `with training.recording():`:
- **An error, or the stop button,** inside the block is added to the record's
  `failures` list: the time, the user, the error, its traceback and the code
  version (uncommitted changes go to `provenance/`). The error is then raised as
  usual, so the notebook still stops and shows it.
- **A block only covers one notebook cell.** Wrap the long cells, e.g. the training
  loop.
- **A killed process is not recorded**, e.g. when the kernel runs out of memory or
  a job is cancelled. The record just stays UNFINISHED.
- **If the work is resumed and finished later,** `finish()` marks it finished and
  the earlier failures are kept as history.
- **`training.fail(exc, note=...)`** records a caught error by hand, e.g. one
  cell type that failed while the loop goes on.

### Resuming a failed or stopped run or training
Re-running a notebook from the top starts a **new** run or training in a fresh
folder. The stopped one is left as it is: FAILED or UNFINISHED, and skipped by
later steps. There are two ways to carry on.

**1. Start again (simplest, and the only option for preprocessing).** Fix the problem
and re-run the whole notebook. Then add a note to the stopped one, so others know
it was replaced:
```
python -m bbtx --run OLD_RUN_ID --note "failed: out of memory, redone as NEW_RUN_ID"
python -m bbtx --training OLD_TRAINING_ID --note "stopped at Mic_combined, redone as NEW_TRAINING_ID"
```
You may delete the old folder if you're sure nothing in it is needed.

**2. Continue the same training (BINN, to skip cell types that are already done).**
Each finished cell type has a result step in `training.json`, and its files are in
the training folder. To run only the missing ones in the same folder, set the
stopped training's id in the notebook and run it from the top, changing nothing else:
```python
RESUME_TRAINING_ID = "261202_153000_isabell"   # None = start a new training
```
`run.start_training(...)` then continues that training instead of creating a new one:
- **The settings are checked.** They must be the ones the training was started
  with, otherwise its cell types would no longer be comparable. If any differ,
  it stops with a list of the differences; to change them, start a new training
  (option 1). Only the time stamp `started_as` may differ.
- **The original time stamp is reused** (`training.settings["started_as"]`), so
  all file names in the training folder match.
- **Cell types that already have a result are skipped.** A cell type that stopped
  partway is started over from epoch 0, since only the best model so far is
  saved, not the full training state.
- **Hyperparameters** already saved for a cell type are reused if
  `TUNE_HYPERPARAMETERS = False`.
- **`summary.csv` lists all cell types,** also those finished before the resume.
- **The resume is logged** as a `resumed` step, with the cell types already done.
  An unknown id, a training of another model or an already finished training is
  refused.
- **`finish()`** then marks the training finished. Its failures stay listed as
  history.

### Notes
Runs, trainings and their steps can each have a note:
- **When starting:** `NOTE` in the notebooks, or `note=` in code.
- **Afterwards,** e.g. "diverged after epoch 200, don't use":
  ```
  python -m bbtx --run RUN_ID --note "use this one"
  python -m bbtx --training TRAINING_ID --note "..."
  python -m bbtx --training TRAINING_ID --step 2 --note "..."
  ```
  `--step` puts the note on one step, numbered as `python -m bbtx` shows them. The
  id of the run or training must be given explicitly. Each
  note is saved with its date and author.

**`run.json` and `training.json` record** the settings and note, the date and time, the user and
machine, and the git commit and branch, with whether there were uncommitted
changes. Those changes are saved as a diff in `provenance/`. For notebooks, only
code and text cells are compared; outputs are ignored, so simply re-running a
notebook doesn't count as a change.

Restart the Jupyter kernel after pulling or editing `bbtx`, since a running kernel
keeps the old version in memory.

### In code
```python
from bbtx import Project

project = Project.at()                      # location from the environment variables
project.raw, project.metadata, project.reactome

# preprocessing: start a new run
# label (optional) is added to the folder name: <YYMMDD_HHMMSS>_<user>_mito10
run = project.new_run("full_pipeline", "mg_200_mc_200_mhvg1000",
                      settings={...}, note="what is different this time", label="mito10")
... write to run.stratified / run.processed ...
run.finish()

# later steps: the latest finished run, or one run by its id alone
run = project.find_run("full_pipeline", "mg_200_mc_200_mhvg1000")
run = project.find_run(run_id="261202_153000_isabell")
run.log_step("masks", note="optional", n_layers=4)
... read run.processed, write run.masks ...

# training: a new training folder on that run
# label (optional) is added to the folder name: <YYMMDD_HHMMSS>_<user>_lr1e-3
training = run.new_training("binn", settings={...}, note="what is different this time",
                            label="lr1e-3")
... write training.models / training.results ...
training.log_step("result", cell_type="exc1", test_auc=0.71)
training.finish()

# record errors: an error raised in the block is saved in training.json, then raised again
with training.recording():
    ... train ...
training.finish()

# start a new training (resume=None) or continue an unfinished one with the same settings
training = run.start_training("binn", resume=None, settings={...}, note="...")
done = training.results_by("cell_type")     # {"Mic_combined": {"test_auc": 0.71, ...}}

# steps on a training, e.g. SHAP: the latest finished BINN training (or pass its id)
training = run.find_training("binn")
training = project.find_training("binn", "261202_153000_isabell_CV")   # any run, by id
training.log_step("shap", note="optional")
... read training.models, write training.shap ...

# a note added afterwards
training.add_note("diverged after epoch 200, don't use")

# the generalisability cohort: a run made for a ROSMAP run, then a training tested on it
gen = project.with_dataset("gse157827")
gen_run = gen.new_run(f"generalize_{run.variant}", run.params, based_on=run, settings={...})
gen_run = gen.find_run(f"generalize_{run.variant}", run.params, based_on=run)   # later steps
evaluation = training.new_evaluation(gen_run, note="...")
... write evaluation.results / evaluation.figures ...
evaluation.log_step("result", cell_type="all_cells_combined", gen_roc_auc=0.64)
evaluation.finish()
training.find_evaluation("gse157827")                  # latest finished one
```
Input folders (`raw`, `metadata`, `reactome`) are never created automatically.
Output folders are created the first time you use them.

### Looking at runs
```
python -m bbtx                                   # folders + all runs, oldest first
python -m bbtx --variant full_pipeline           # runs of one pipeline only
python -m bbtx --run full_pipeline mg_200_mc_200_mhvg1000            # latest run
python -m bbtx --run RUN_ID                                          # one run, by id
python -m bbtx --run RUN_ID --training                               # its latest training
python -m bbtx --training TRAINING_ID                                # one training, by id
python -m bbtx --training TRAINING_ID --evaluation                   # its latest evaluation
```
- **The run list** shows each run's id, status (finished, FAILED or UNFINISHED), commit,
  branch, steps, number of trainings and note. A `+changes` after the commit means
  it ran with uncommitted code.
- **`--run`** shows one run's folders, settings, notes and numbered steps, and
  lists its trainings.
- **`--training`** shows the same for one training.
- **`--json`** prints the raw `run.json` or `training.json` instead.

All commands accept `--location` and `--dataset`.

### Completing ids in notebooks
No need to look up ids in the folders: type any part of one inside the quotes (a label,
a user name, part of the date; case is ignored) and ask for completions. In VS Code that
is **Ctrl+Space**, in JupyterLab **Tab**.
```python
TRAINING_ID = "mito       # -> "261212_143005_isabell_mito10"
GEN_DATASET = "           # -> every dataset folder, e.g. "gse157827"
run = project.find_run(run_id="1203
!python -m bbtx.report mito
```
What is offered depends on the variable name: `...DATASET` gives datasets, `...TRAINING...`
training ids, `...EVAL...` evaluation ids, `...RUN...` run ids (`RUN_ID`, `GEN_RUN_ID`,
`run_id=`), `...PARAMS` and `...VARIANT` the run settings and pipelines. Any other string
gets all ids containing what you typed.

- **Run the cell that creates `project` first.** The ids come from its data root.
- **It turns on by itself** when a notebook imports `bbtx`. If it can't (e.g. IPython
  older than 8.6), `import bbtx` prints a warning saying why.
- **New folders appear within 10 seconds.** Asking for completions never creates folders.

Details are in [bbtx/completion.py](bbtx/completion.py).

## Migrating data from the old layout
Data from before `bbtx` (`processed_data/completed/...`, `PathwayData/...`,
`figures/...`, `results/...`) can be moved into the new layout with
`bbtx.migrate_layout`. It works like this:
- **Dry run by default:** it only prints the planned moves; add `--apply` to move.
- **Moves, never copies or overwrites:** the moves are renames, instant on the same
  disk. A file that already exists at the destination is left where it is and
  reported.
- **Log:** every move is written to `<new root>/migration_log_<time>.tsv`.
- **Old runs** become `runs/<variant>/<params>/<YYMMDD_HHMMSS>_migrated/`:
  - dated by their newest file
  - marked finished, with the code version recorded as unknown
- **Anything that can't be tied to one run** goes to `datasets/<dataset>/legacy/`,
  e.g. old `results/`, unkeyed split files, and SHAP figures.
- **Runs already in the new layout without a run id** are upgraded the same way, so
  the command is safe to run again.
- **Model files saved directly in a run** (`models/binn/`, `results/binn/`,
  `results/shap/`, `results/svm/`, from before training folders existed) are grouped
  into `trainings/<YYMMDD_HHMM>00_migrated/` by the time stamp in their file names.
  SHAP files go with the BINN training of the same time stamp. Files without a time
  stamp stay where they are and are listed. If a run gets its run id in the same
  go, run the command once more to group its model files.

Steps:
1. Make sure nobody is running jobs on the data, and that nothing still uses the
   old `pipeline_paths*.py` code.
2. Dry run, and read the output, especially the conflicts and leftovers at the end:
   ```
   python -m bbtx.migrate_layout --old-data <old data folder> --new-root <new root>
   ```
3. Run the same command with `--apply`.
4. Check the result with `python -m bbtx --location <new root>`.

Options:

| Option            | Use                                                                     |
|-------------------|-------------------------------------------------------------------------|
| `--old-data`      | old folder containing `processed_data/`, `figures/`, `results/`, ...    |
| `--new-root`      | new data root (a directory path)                                        |
| `--old-pathways`  | old `PathwayData/` if not inside `--old-data`                           |
| `--no-pathways`   | skip `PathwayData` (already moved with another dataset)                 |
| `--dataset`       | target dataset (default `rosmap`; `gse157827` for generalisability)     |
| `--tag`           | run id suffix (default `migrated`)                                      |

Examples:
```
# workstation: the shared folder, then each person's old workspace into shared
python -m bbtx.migrate_layout --old-data <mount>/workspaces/shared/data --new-root <mount>/workspaces/shared
python -m bbtx.migrate_layout --old-data <mount>/workspaces/$USER --new-root <mount>/workspaces/shared \
    --tag migrated_$USER

# the generalisability cohort, into the same root (PathwayData already moved)
python -m bbtx.migrate_layout --old-data <old test data folder> --new-root <mount>/workspaces/shared \
    --dataset gse157827 --no-pathways

# local simulated data (Windows)
python -m bbtx.migrate_layout --old-data simulated\data --old-pathways simulated\PathwayData --new-root simulated
```
Use `--tag migrated_<name>` when moving a personal workspace into shared, so it's
clear whose runs they were.

## Cite 
```
@article{BBTX11-VT26-07,
  title = {Partytime epic BINN lets go},
  volume = {...},
  ISSN = {.....},
  url = {doi..... länk},
  DOI = {doi, bara nummer},
  number = {...},
  journal = {....},
  publisher = {...},
  author = {Nordmark, Isabell and Mathiassen, Thomas and Edblad, Kasper and Antonsson, Lucas},
  year = {2026},
  month = ... 
}
```

## Contributors
All associated with **Chalmers University of Technology**
- Isabell Nordmark, Software Engineering
- Kasper Edblad, Software Engineering
- Thomas Mathiassen, Software Engineering
- Lucas Antonsson, Biomedical Engineering
