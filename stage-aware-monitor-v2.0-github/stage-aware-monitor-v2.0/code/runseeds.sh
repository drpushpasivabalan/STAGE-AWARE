for s in "$@"; do python3 run_all.py $s 2>&1 | tail -1; done
