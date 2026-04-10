set -euo pipefail

ENV_NAME="openff_env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then

    conda env update -n "$ENV_NAME" \
        -f "${SCRIPT_DIR}/environment.yml" --prune
else
    conda env create -n "$ENV_NAME" \
        -f "${SCRIPT_DIR}/environment.yml"
fi

echo " Установка завершена"

