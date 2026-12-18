#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .runtime
checkout() {
    local dest=.runtime/$1
    if [[ ! -e $dest ]]; then
        git clone --no-checkout -- "${2:?Set ROSWORLD_REPO_URL to the authorized ROSWorld Git URL or local clone}" "$dest"
        git -C "$dest" checkout --detach "$3"
    fi
    [[ $(git -C "$dest" rev-parse HEAD) == "$3" ]] || { echo "Expected $3 in $dest" >&2; exit 1; }
}
deb() {
    local file=.runtime/desktop-packages/${2##*/}
    curl -fLsS --retry 3 "https://archive.ubuntu.com/ubuntu/pool/universe/$2" -o "$file.part"
    echo "$1  $file.part" | sha256sum -c - || return 1
    mv "$file.part" "$file"
}
case ${1:-} in
    desktop)
        mkdir -p .runtime/desktop-packages
        export -f deb
        xargs -P 4 -n 2 bash -ec 'deb "$@"' _ < desktop.sha256 ;;
    vm)
        cd .runtime
        curl -fL --retry 3 -C - -o Ubuntu.zip https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/a5d9c3eaae98eebf6e3a0beb84e7e47cf72ae133/Ubuntu.qcow2.zip
        echo 'b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712  Ubuntu.zip' | sha256sum -c -
        unzip -jn Ubuntu.zip '*Ubuntu.qcow2'
        qemu-img info Ubuntu.qcow2 ;;
    x5)
        checkout RoboDojo https://github.com/RoboDojo-Benchmark/RoboDojo.git 1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e
        git -C .runtime/RoboDojo submodule update --init --recursive third_party/curobo
        python=${ROSWORLD_PYTHON:-.runtime/venv/bin/python}
        "$python" -c 'from huggingface_hub import snapshot_download
snapshot_download("RoboDojo-Benchmark/RoboDojo", repo_type="dataset", revision="7289160159f99f9a65d3dc56921b053e14676326", allow_patterns="Assets/Robots/x5/*", local_dir=".runtime/RoboDojo", max_workers=4)'
        (cd .runtime/RoboDojo && python3 utils/update_embodiment_config_path.py) ;;
    *) echo 'Usage: bash resources.sh {desktop|vm|x5}' >&2; exit 2 ;;
esac
