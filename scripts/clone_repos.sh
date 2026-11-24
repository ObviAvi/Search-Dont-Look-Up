#!/bin/sh
# Full clones (no checkout) of the 15 Verified + Pro repos into data/repos/, for src.checker.
# Files are read with `git show <base_commit>:<path>`. Roughly a few GB.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/repos
cd data/repos
for r in django/django sympy/sympy sphinx-doc/sphinx matplotlib/matplotlib scikit-learn/scikit-learn \
         astropy/astropy pydata/xarray pytest-dev/pytest pylint-dev/pylint psf/requests mwaskom/seaborn \
         pallets/flask ansible/ansible internetarchive/openlibrary qutebrowser/qutebrowser; do
  d=$(echo "$r" | sed 's#/#__#')
  [ -d "$d" ] || git clone -q --no-checkout "https://github.com/$r.git" "$d" &
done
wait
