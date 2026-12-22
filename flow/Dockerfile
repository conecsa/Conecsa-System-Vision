# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

# Custom Node-RED image with Conecsa nodes pre-installed.
# Pinned by digest (the 5.0.12 tag on 2026-12-22) so a registry-side
# retag can never change what ships; bump deliberately by updating the digest.
FROM nodered/node-red@sha256:00fffe22270e5d7428240f1ba249dcb5ef7559e2744ffe0878d6d5eb94d032c8

# Install theme collection (pinned; no floating latest)
RUN npm install --prefix /usr/src/node-red @node-red-contrib-themes/theme-collection@5.0.1

COPY nodes/conecsa-system-vision /usr/src/node-red/node_modules/@conecsa/node-red-contrib-conecsa-system-vision

# Config + initial flow are baked into a seed dir; the entrypoint refreshes the
# config into the /data volume on every start (so settings.js changes apply on
# redeploy) while preserving user flows/credentials.
USER root
COPY settings.js admin-token.js theme-auto.css conecsa_white_logo.png flows.json /usr/src/node-red/conecsa-seed/
COPY conecsa-entrypoint.sh /usr/src/node-red/conecsa-entrypoint.sh
RUN chmod +x /usr/src/node-red/conecsa-entrypoint.sh \
    && chown -R node-red:node-red /data /usr/src/node-red/conecsa-seed
USER node-red

ENTRYPOINT ["/usr/src/node-red/conecsa-entrypoint.sh"]
