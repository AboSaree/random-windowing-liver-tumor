# Sourced by every job script. EDIT the team number once, here.
export TEAM="/data/iyassine/cw-26-dl-5"      # <-- replace <N> with your team number (1..9)
export PYTHONUNBUFFERED=1
case "$TEAM" in *"<N>"*) echo "env.sh: put your team number in TEAM first"; exit 1;; esac
