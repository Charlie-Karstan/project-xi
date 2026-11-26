PYTHON ?= python

.PHONY: verify primary benchmarks state-ablations response-ablations allocator-ablations ablations monitor all demo figures

verify:
	$(PYTHON) scripts/verify_release.py

primary:
	$(PYTHON) scripts/reproduce_primary.py

benchmarks:
	$(PYTHON) scripts/reproduce_state_benchmarks.py

state-ablations:
	$(PYTHON) scripts/reproduce_state_ablations.py

response-ablations:
	$(PYTHON) scripts/reproduce_response_ablations.py

allocator-ablations:
	$(PYTHON) scripts/reproduce_allocator_ablations.py

ablations: state-ablations response-ablations allocator-ablations

monitor:
	$(PYTHON) -m nbconvert --to notebook --execute notebooks/xi_diagnostics.ipynb --stdout --ExecutePreprocessor.timeout=600 > /dev/null

all:
	$(PYTHON) scripts/reproduce_all.py

demo:
	$(PYTHON) scripts/run_demo.py

figures:
	$(PYTHON) scripts/generate_figures.py
