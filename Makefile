PY := python3
.PHONY: all data clean_step classify recurring forecast default readme test clean

all: data results/s1_clean.json results/s2_classify.json results/s3_recurring.json results/s4_forecast.json results/s5_default.json test README.md

data:
	cd src && $(PY) download.py

results/s1_clean.json: src/s1_clean.py src/download.py
	cd src && $(PY) s1_clean.py
results/s2_classify.json: results/s1_clean.json src/s2_classify.py data/labels/hand_labels_200.csv
	cd src && $(PY) s2_classify.py
results/s3_recurring.json: results/s1_clean.json src/s3_recurring.py
	cd src && $(PY) s3_recurring.py
results/s4_forecast.json: results/s1_clean.json src/s4_forecast.py
	cd src && $(PY) s4_forecast.py
results/s5_default.json: results/s1_clean.json src/s5_default.py src/features.py
	cd src && $(PY) s5_default.py

test: results/s1_clean.json
	$(PY) -m pytest -q tests

README.md: results/s2_classify.json results/s3_recurring.json results/s4_forecast.json results/s5_default.json src/s6_readme.py
	cd src && $(PY) s6_readme.py

clean:
	rm -rf data/processed results/*.json README.md
