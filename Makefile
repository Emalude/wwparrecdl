PYTHON ?= python

.PHONY: install test lint experiments clean

install:  ## editable install with all optional dependencies; builds the simulator
	$(PYTHON) -m pip install -e ".[dev]"

test:  ## run the test suite
	$(PYTHON) -m pytest

lint:  ## static checks
	$(PYTHON) -m ruff check .

experiments:  ## rerun every experiment (about 10.5 hours on 10 cores; see experiments/README.md)
	$(PYTHON) experiments/timestep_convergence.py
	$(PYTHON) experiments/ridge_validation.py --threshold 15 --tag _thr15
	$(PYTHON) experiments/ridge_validation.py --threshold 10 --tag _thr10
	$(PYTHON) experiments/corrected_ridge.py --threshold 15 --tag _thr15
	$(PYTHON) experiments/corrected_ridge.py --threshold 10 --tag _thr10
	$(PYTHON) experiments/corrected_ridge.py --threshold 15 --dt 0.25 --tag _thr15_dt025
	$(PYTHON) experiments/recovery_scaling.py simulate
	$(PYTHON) experiments/recovery_scaling.py train
	$(PYTHON) experiments/theory_ridge.py
	$(PYTHON) experiments/design_bank.py --threshold 15
	$(PYTHON) experiments/design_bank.py --threshold 10
	$(PYTHON) experiments/posterior_design.py
	$(PYTHON) experiments/threshold_design.py simulate
	$(PYTHON) experiments/threshold_design.py fit
	$(PYTHON) experiments/estimator_checks.py
	$(PYTHON) experiments/neural_design.py simulate
	$(PYTHON) experiments/neural_design.py fit
	$(PYTHON) experiments/neural_checks.py realism
	$(PYTHON) experiments/neural_design.py simulate --part 1
	$(PYTHON) experiments/neural_checks.py budget
	$(PYTHON) experiments/roitman_behaviour.py simulate
	$(PYTHON) experiments/roitman_behaviour.py fit
	$(PYTHON) experiments/roitman_behaviour.py diagnose
	$(PYTHON) experiments/steinemann_lip.py extract
	$(PYTHON) experiments/steinemann_lip.py simulate
	$(PYTHON) experiments/steinemann_lip.py analyse
	$(PYTHON) experiments/steinemann_lip.py posterior

clean:  ## remove build products
	rm -rf build dist src/*.egg-info src/wwparrecdl/_simulator.c src/wwparrecdl/*.so .pytest_cache .ruff_cache
