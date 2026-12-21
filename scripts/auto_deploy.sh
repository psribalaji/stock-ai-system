#!/bin/bash
# scripts/auto_deploy.sh — Auto-pull and restart if new commits detected.
# Add to crontab: */5 * * * * /home/ubuntu/stock-ai-system/scripts/auto_deploy.sh >> /home/ubuntu/deploy.log 2>&1

REPO_DIR="/home/ubuntu/stock-ai-system"
VENV="$REPO_DIR/.venv/bin"
SERVICE="stockai"

cd "$REPO_DIR"

# Fetch latest without merging
git fetch origin main --quiet 2>&1 || { echo "$(date): git fetch failed"; exit 1; }

LOCAL=$(git rev-parse HEAD)
REMOTE=$(git rev-parse origin/main)

if [ "$LOCAL" = "$REMOTE" ]; then
    exit 0  # Already up to date
fi

echo "$(date): New commits detected ($LOCAL → $REMOTE)"

# Hard-reset to remote — remote (GitHub) is always the source of truth.
# Any local changes on the server are intentional only if pushed to GitHub first.
git reset --hard origin/main --quiet
if [ $? -ne 0 ]; then
    echo "$(date): git reset failed — aborting"
    exit 1
fi

# Install any new dependencies quietly
$VENV/pip install -r requirements.txt --quiet 2>/dev/null

# Sync service file — copy repo version to systemd and reload if it changed
INSTALLED="/etc/systemd/system/$SERVICE.service"
REPO_SERVICE="$REPO_DIR/scripts/$SERVICE.service"
if ! diff -q "$REPO_SERVICE" "$INSTALLED" > /dev/null 2>&1; then
    echo "$(date): Service file changed — reloading systemd"
    sudo cp "$REPO_SERVICE" "$INSTALLED"
    sudo systemctl daemon-reload
fi

# Restart the service
sudo systemctl restart $SERVICE
if [ $? -ne 0 ]; then
    echo "$(date): systemctl restart failed"
    exit 1
fi
echo "$(date): Deployed $(git rev-parse --short HEAD) and restarted $SERVICE"

# Did the money still add up afterwards? Reads the account, alerts only when a
# figure is blank or cash plus holdings disagrees with the account value, and
# says nothing when all is well. Read-only: it places nothing and cancels
# nothing. Its exit status is recorded here but never fails the deploy — the
# release is already out, and a broker that would not answer is not a reason to
# call the deploy broken.
# STOCKAI_POST_DEPLOY is what permits the check to send an alert, and this is
# the only place it is ever set: a hand-run of the script reports to the console
# instead of to the channel.
STOCKAI_POST_DEPLOY=1 $VENV/python "$REPO_DIR/scripts/post_deploy_check.py" "$(git rev-parse --short HEAD)"
echo "$(date): post-deploy money check exited $?"
