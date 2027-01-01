# Recipes sit on the target line so this file needs no tab indentation.
PY := .venv/bin/python -I

.PHONY: setup data test bench export final rescore update serve

setup: ; python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"
data: ; $(PY) -m bossbid.io
test: ; $(PY) -m pytest -q
bench: ; $(PY) -m bossbid.bench
export: ; $(PY) -m bossbid.export
final: ; $(PY) -m bossbid.bench --final
update: data ; $(PY) -m bossbid.bench --latest && $(PY) -m bossbid.export
serve: ; python3 -m http.server 8123 -d web
rescore: ; $(PY) -m bossbid.bench --final --rescore
