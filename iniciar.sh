#!/usr/bin/env bash
# Abre o Tradutor de Libras no Mac ou no Linux.
# Na primeira vez, cria o ambiente "libras" do Miniconda (alguns minutos);
# nas proximas, so abre o programa.
#
#   bash iniciar.sh

cd "$(dirname "$0")" || exit 1

# Encontra o conda mesmo que o terminal ainda nao tenha rodado "conda init"
if ! command -v conda >/dev/null 2>&1; then
    for base in "$HOME/miniconda3" "$HOME/opt/miniconda3" "/opt/miniconda3" \
                "/opt/homebrew/Caskroom/miniconda/base" "/usr/local/Caskroom/miniconda/base" \
                "$HOME/miniforge3" "$HOME/anaconda3" "/opt/anaconda3"; do
        if [ -f "$base/etc/profile.d/conda.sh" ]; then
            . "$base/etc/profile.d/conda.sh"
            break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    echo ""
    echo "Nao encontrei o Miniconda."
    echo "Instale em https://www.anaconda.com/download/success (opcao Miniconda),"
    echo "feche e abra o Terminal e rode este arquivo de novo."
    exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "libras"; then
    echo "Primeira vez: criando o ambiente do projeto (pode levar alguns minutos)..."
    if ! conda env create -f environment.yml; then
        echo ""
        echo "Nao foi possivel criar o ambiente. Confira a mensagem acima."
        exit 1
    fi
fi

conda activate libras
python scripts/gui_app.py
