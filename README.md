# Kronecker-9B for MulTaBench text classification

The [960 adapters on Hugging Face](https://huggingface.co/outerproduct/kronecker-9b-multabench/tree/738ce9e55087b3124c49314ddbc34187a5503be5)
cover 10 core and 10 extended text classification datasets, with six folds and eight seeds per fold.

## Setup

Run from this directory on an H100 using the pinned MulTaBench environment.

```sh
git clone https://github.com/alanarazi7/MulTaBench ../MulTaBench
git -C ../MulTaBench fetch origin pull/338/head
git -C ../MulTaBench checkout 847cd425f8d05fd34bb01234f9b846dc860d68a1
(cd ../MulTaBench && source init.sh kronecker)
export PYTHONPATH="$PWD/../MulTaBench${PYTHONPATH:+:$PYTHONPATH}"
```

## Text classification

The [classifier](classification/__main__.py) uses the [Kronecker wrapper](https://github.com/alanarazi7/MulTaBench/blob/847cd425f8d05fd34bb01234f9b846dc860d68a1/multabench/baselines/kronecker.py)
from the pinned checkout. Each prompt includes up to eight nearby training rows and their
labels. Seeds 42–49 each predict a distribution over the class options. We average their
log probabilities and renormalize.

```sh
../MulTaBench/.venv-kronecker/bin/python -m classification MUL_TEXT_WINE_REVIEW 0
```

The command downloads the eight adapters for the fold and reports AUROC for binary tasks
or log loss for multiclass tasks. Use `--train` to fit all eight members locally or
`--adapters PATH` to read a local copy of the adapter repository.

The [OuterProduct launcher](classification/launch.py) also supports training individual
[seeds](classification/seed.py) and [scoring](classification/predict.py) complete ensembles.
Use `uv run --project classification --locked classification/launch.py --help` for options.

The [code](LICENSE) uses PolyForm Noncommercial 1.0.0. The adapters use CC BY-NC 4.0.
