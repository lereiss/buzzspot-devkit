# BuzzSpot Challenge Development Kit

![Demo](docs/buzzset_header.gif)

[BuzzsSpot](https://www.codabench.org/competitions/16441/) is a challenge for object detection of pollinators in real agricultural fields. Together with the [BuzzsSet](https://phenoroam.phenorob.de/geonetwork/srv/eng/catalog.search#/metadata/e5fb8e49-cbdf-4846-af7d-044a92ef7fae) dataset , we provide a development kit that provides:

- conversion script,`buzzspot-convert_to` which converts the dataset into a standard Single-Frame-Dataset 
- an example for a data loader
- visualization functions for plotting samples
- evaluation scripts, `buzzspot-eval`,``buzzspot-eval-detailed``, used for evalution of COCO style predictions
- validator, called `buzzspot-validator`, checking Codabench submission file for consistency



## Getting started

1. [Download](https://phenoroam.phenorob.de/geonetwork/srv/eng/catalog.search#/metadata/e5fb8e49-cbdf-4846-af7d-044a92ef7fae) the dataset.
2. [Install](#install-packages) the development kit:
3. Decide if you wanna go forward with the **'Multi-Frame**' Dataset (~33GB) or you only want to use the [**'Single-Frame'**](#conversion-to-single-frame-dataset-buzzspot-convert_to) Dataset (~6GB)
4. Explore the data with the [viz tutorial notebook](1_buzzspot_viz_example.ipynb).
5. Explore Inference and Evaluation with a pretrained RF-DETR model in the [eval notebook](2_buzzspot_inference_eval_example.ipynb).



If you discover a problem or have general questions regarding the dataset, don't hesitate to open an issues. We will try to resolve your issue as quickly as possible.

## Install packages

```bash
git clone https://github.com/lereiss/buzzset-dev-kit-test.git
cd buzzset-dev-kit-test
```
and use the pyproject.toml with (using pip or uv package manager):
### via [**uv**](https://docs.astral.sh/uv/) package manager

```bash
uv sync
source .venv/bin/activate
```
If you wanna use the [eval notebook](2_buzzspot_inference_eval_example.ipynb) you have to install additional packages with:
```bash
uv sync --extra inference
source .venv/bin/activate
```

### or via **pip** 
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
```bash
pip install -e ".[inference]"
```

## Conversion to Single-Frame-Dataset (`buzzspot-convert_to`)

The Dataset for this challenge consits of annotated **'key_frames'**. Each *keyframe* comes with the *5 previous frames* to allow encorporating the temporal context. If you only wanna use Single Frame Detection, use `convert_to` to convert the BuzzSet into the standard 'coco' or 'yolo' format for single frame detection. It will only copy the key_frames so it comes with a smaller footprint of ~6GB.

```bash 
$ buzzspot-convert_to /path/to/BuzzSet ./output_dir --format coco
$ buzzspot-convert_to /path/to/BuzzSet ./output_dir --format yolo
```
- `buzzset_path` path to you multifame BuzzSet
- `output_dir` path where the Single-Frame-Dataset should be saved
- `--format` coco or yolo 

## Evaluation scripts (`buzzspot-eval`)


For evaluating and computing the COCO metrics, you can run the `buzzspot-eval` tool as follows:

```bash
$ buzzspot-eval --res predictions.json --ref annotations.json -o OUTPUT
```
 - `--res` Input Prediction json file path
 - `--ref` Input Reference json file path
 - `-o` output directory to store the eval results


For a more detailed evaluation with additional plots you can use the 'buzzspot-eval-detailed' script:

```bash
$ buzzspot-eval-detailed  --res predictions.json --ref annotations.json -o OUTPUT [-conf CONF] [-iou IOU] [-r]
```
 - `--res` Input Prediction json file path
 - `--ref` Input Reference json file path
 - `-o` output directory to store the eval results
-  `-conf`   score filter on predictions
-  `-iou`   IoU threshold matching predictions and annotations
-  `-r`  whether a html-overview should be generated



## Codabench Submission Validator (`buzzspot-validator`)

Before you submit a zip file to our Codabench competition, you can use the `validator` to check your submission for consistency. The tool is also part of this repository:

```bash 
$ buzzspot-validator --submission <zipfile> --test_file <test.json>
```
- `--submission` is the zip file that you want to submit to the corresponding benchmark on Codabench.
- `--test_file` is the given challenge test.json. Is used to check if all predictions are only done for *key_frame* images.



## Scoring BuzzSpot Challenge ( `docs/scoring_program_challenge`)

Submissions are scored automatically with **Mean Average Precision (mAP)** at IoU 0.5, the standard metric for object-detection challenges. For reference the used scoring script can be found in`docs/scoring_program_challenge.py`.


## Layout

| File                  | Purpose                                                          |
|-----------------------|------------------------------------------------------------------|
| `1_buzzspot_viz_example.ipynb`        |  Load the data and viz some samples              |
| `1_buzzspot_inference_eval_example.ipynb`        |  Single Frame Inference and evaluation |
|     -------*src/buzzspot*             |        |
| `buzzset_loader.py`                   | keyframe-only Dataset                             |
| `inference.py`                        | SAHI sliced RF-DETR                               |
| `visualize.py`                        | GT/pred boxes + temporal context gif              |
|-------*src/buzzspot/evaluate*       |        |
| `evaluate_basic.py`                   |   eval with standard COCO metrics                 |
| `evaluate_detailed.py`                |   eval with additional plots                      |
|-------*src/buzzspot/tools*            |        |
| `convert_to.py`                       | conversion to Single-Frame Dataset                 |
| `validator.py`                        |  validation of Codabench submission .zip          |

## License

**Question:**  What are the usage restrictions of the BuzzSet dataset?  
**Answer:** We distribute the dataset using the CC BY-NC 4.0 license, which allows research but also commercial usage as long as the dataset is properly attributed. 

**(A preprint of the dataset will be published in the run-up to the workshop)** 



