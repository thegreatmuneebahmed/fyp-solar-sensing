#!/usr/bin/env bash
# Push the application to the server, then restart it.
# Usage: ./scripts/deploy.sh user@host
# Needs SSH key login to the server. The first install of the Python packages
# on the server is described in README.md.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${1:?usage: deploy.sh user@host}"
APP_DIR="solar-sensing"
SSH=(ssh -o BatchMode=yes)

echo "Copying to ${REMOTE}:~/${APP_DIR} ..."
"${SSH[@]}" "${REMOTE}" "mkdir -p ~/${APP_DIR}/frontend ~/${APP_DIR}/data ~/${APP_DIR}/logs ~/${APP_DIR}/deploy"
rsync -az --delete -e "${SSH[*]}" --exclude __pycache__ \
    "${ROOT_DIR}/backend" "${ROOT_DIR}/requirements.txt" "${REMOTE}:${APP_DIR}/"
rsync -az --delete -e "${SSH[*]}" --exclude __pycache__ "${ROOT_DIR}/frontend/" "${REMOTE}:${APP_DIR}/frontend/"
rsync -az -e "${SSH[*]}" "${ROOT_DIR}/deploy/ecosystem.config.js" "${REMOTE}:${APP_DIR}/deploy/"
if [[ -f "${ROOT_DIR}/.env" ]]; then
    rsync -a -e "${SSH[*]}" --chmod=F600 "${ROOT_DIR}/.env" "${REMOTE}:${APP_DIR}/.env"
fi

echo "Restarting..."
"${SSH[@]}" "${REMOTE}" 'export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh" >/dev/null
    pm2 startOrReload ~/solar-sensing/deploy/ecosystem.config.js --update-env && pm2 save --force >/dev/null
    for _ in $(seq 1 90); do curl -sf http://127.0.0.1:3000/api/health >/dev/null && break; sleep 2; done
    curl -sf http://127.0.0.1:3000/api/health && echo'
echo "Deployed: http://${REMOTE#*@}:3000"
