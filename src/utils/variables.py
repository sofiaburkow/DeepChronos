"""The folders of the repository. The data can be elsewhere: set the variable DEEPCHRONOS_DATA_DIR."""

import os
import sys
import pathlib



this_file_path = pathlib.Path(__file__).resolve()
PATH_REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PATH_REPO))
DEFAULT_LOG_FOLDER = PATH_REPO.joinpath('logs')
DEFAULT_MODELS_FOLDER = PATH_REPO.joinpath('ckpts')
DEFAULT_DATASETS_FOLDER = pathlib.Path(os.environ.get('DEEPCHRONOS_DATA_DIR', PATH_REPO.joinpath('data')))
DEFAULT_EXPERIMENTS_FOLDER = PATH_REPO.joinpath('experiments')
DEFAULT_PRETRAINED_FOLDER = PATH_REPO.joinpath('pretrained')
DEFAULT_METRICS_FOLDER = PATH_REPO.joinpath('metrics')
DEFAULT_OUT_FOLDER = PATH_REPO.joinpath('outs')
DEFAULT_PLOTS_FOLDER = PATH_REPO.joinpath('plots')

