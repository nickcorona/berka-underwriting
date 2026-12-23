PY := python3
TRANS := data/processed/transactions.parquet
SCORES := data/processed/loan_scores.parquet
.PHONY: all data test clean

all: data results/s1_clean.json results/s2_classify.json results/s3_recurring.json results/s4_forecast.json results/s5_default.json results/s6_decision.json test README.md

data:
	cd src && $(PY) download.py

# Steps 1 and 5 also write the data files that later steps read, so those files are the targets.
$(TRANS): src/s1_clean.py src/download.py | data
	cd src && $(PY) s1_clean.py
results/s1_clean.json: $(TRANS) ;
results/s2_classify.json: $(TRANS) src/s2_classify.py data/labels/hand_labels_200.csv
	cd src && $(PY) s2_classify.py
results/s3_recurring.json: $(TRANS) src/s3_recurring.py
	cd src && $(PY) s3_recurring.py
results/s4_forecast.json: $(TRANS) src/s4_forecast.py
	cd src && $(PY) s4_forecast.py
$(SCORES): $(TRANS) src/s5_default.py src/features.py
	cd src && $(PY) s5_default.py
results/s5_default.json: $(SCORES) ;
results/s6_decision.json: $(SCORES) src/s6_decision.py
	cd src && $(PY) s6_decision.py

test: $(TRANS) results/s6_decision.json
	$(PY) -m pytest -q tests

README.md: results/s1_clean.json results/s2_classify.json results/s3_recurring.json results/s4_forecast.json results/s5_default.json results/s6_decision.json src/s7_readme.py
	cd src && $(PY) s7_readme.py

clean:
	rm -rf data/processed results/*.json results/*.png README.md
