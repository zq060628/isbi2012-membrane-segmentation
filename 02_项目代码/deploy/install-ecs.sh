#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" != 0 || $# != 1 ]]; then
    printf 'Usage: sudo bash deploy/install-ecs.sh PUBLIC_IPV4\n' >&2
    exit 2
fi

public_ip="$(python3 -c 'import ipaddress, sys; print(ipaddress.IPv4Address(sys.argv[1]))' "$1")"
cd -- "$(dirname -- "$0")/.."
app_dir="$(pwd -P)"
acme_dir="/var/www/cv-isbi-acme"
nginx_config="/etc/nginx/conf.d/cv-isbi.conf"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y nginx python3-venv libgomp1 ca-certificates curl

python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements-demo.txt
python3 -m venv .acme
.acme/bin/python -m pip install --no-cache-dir certbot==5.10.0

cat > /etc/systemd/system/cv-isbi.service <<EOF
[Unit]
Description=ISBI membrane segmentation demo
After=network.target

[Service]
Type=simple
DynamicUser=yes
WorkingDirectory=$app_dir
Environment=OMP_NUM_THREADS=2
Environment=OPENBLAS_NUM_THREADS=1
ExecStart=$app_dir/.venv/bin/python -B -m uvicorn demo_server:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now cv-isbi.service

install -d -m 0755 "$acme_dir"
cat > "$nginx_config" <<EOF
server {
    listen 80;
    server_name $public_ip;
    location ^~ /.well-known/acme-challenge/ {
        root $acme_dir;
        try_files \$uri =404;
    }
    location / {
        return 308 https://$public_ip\$request_uri;
    }
}
EOF
nginx -t
systemctl enable --now nginx
systemctl reload nginx

.acme/bin/certbot certonly --non-interactive --agree-tos --register-unsafely-without-email \
    --preferred-profile shortlived --webroot --webroot-path "$acme_dir" \
    --cert-name cv-isbi --ip-address "$public_ip"

cat >> "$nginx_config" <<EOF

limit_req_zone \$binary_remote_addr zone=isbi_uploads:1m rate=3r/s;
server {
    listen 443 ssl;
    server_name $public_ip;
    ssl_certificate /etc/letsencrypt/live/cv-isbi/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/cv-isbi/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;

    add_header X-Content-Type-Options nosniff always;
    add_header Referrer-Policy no-referrer always;
    client_max_body_size 2m;

    location = /api/segment {
        limit_req zone=isbi_uploads burst=4 nodelay;
        limit_req_status 429;
        proxy_request_buffering off;
        proxy_http_version 1.1;
        proxy_pass http://127.0.0.1:8000;
    }
    location / {
        proxy_pass http://127.0.0.1:8000;
    }
}
EOF
nginx -t
systemctl reload nginx
curl --retry 5 --retry-connrefused --silent --show-error --fail \
    http://127.0.0.1:8000/api/health
printf '\nPublic demo: https://%s/\n' "$public_ip"
